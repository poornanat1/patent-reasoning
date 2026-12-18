"""The score and the written feedback GEPA optimizes against.

The reported metrics are rates over a whole split (macro-F1, citation precision, agreement
with the examiner's pin cites). GEPA needs a score per example, and text that says what went
wrong. ``score_example`` gives each example up to three parts, from the same checks the
reports use (``eval.decision``, ``eval.faithfulness``):

- **decision**: the overlap of the predicted and the examiner's decision classes (Jaccard),
  1 for an exact match and partial credit when one of several grounds is right.
- **citations**: of what the output cites, the share that holds up: passages that exist,
  belong to their document and lexically support their limitation; references that are in
  the input; disclosed limitations that have a valid passage; "supported" claimed only when
  every limitation is mapped. Counted only when the output cites something.
- **agreement**: of the limitations the examiner pinned to passages, the share the output
  marks disclosed with at least one of the same passages. Counted only when there are any.

The score is the weighted mean of the parts that apply. The decision carries most of the
weight, so an exact decision always outscores a wholly wrong one.
The mean over examples follows macro-F1 only if the classes are balanced, so the examples
GEPA sees are sampled with equal numbers per class (``balanced_sample``).

``feedback`` writes what the examiner decided and why, and lists each citation problem by
its ID. Each pipeline stage is told about the part it controls: the parser about the
decision and the formal grounds, the mapper about citations and the examiner's pin cites,
the analyzer about grounds, references and the evidence status. The score is the same for
every stage.

The examiner's text is used here, so these functions only ever see train examples
(``scripts/optimize_gepa.py``).
"""

from __future__ import annotations

import json
import random
from collections import Counter

from patent_reasoning.data.claim_records import word_coverage
from patent_reasoning.eval.decision import predicted
from patent_reasoning.eval.faithfulness import SUPPORT_FLOOR, check
from patent_reasoning.schema import DECISION_CLASSES, NO_REJECTION, PRIOR_ART_STATUTES, Example

WEIGHTS = {"decision": 0.7, "citations": 0.15, "agreement": 0.15}
MAX_EXAMINER_CHARS = 1500
STAGES = ("parser", "mapper", "analyzer")


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def parts(example: Example, text: str) -> dict[str, float | None]:
    """Each part of the score in [0, 1], or None where it doesn't apply."""
    pred = predicted(text)
    gold = example.target.decision
    decision = len(gold & pred) / len(gold | pred) if pred is not None else 0.0
    c = check(example, text)
    held = [
        _ratio(c["passages_supporting"], c["passages_cited"]),
        _ratio(c["references_cited"] - c["references_missing"], c["references_cited"]),
        _ratio(c["limitations_disclosed"] - c["disclosed_without_valid_passage"],
               c["limitations_disclosed"]),
        _ratio(c["supported_claimed"] - c["supported_overclaimed"], c["supported_claimed"]),
    ]  # fmt: skip
    held = [h for h in held if h is not None]
    return {
        "decision": decision,
        "citations": sum(held) / len(held) if held else None,
        "agreement": _ratio(c["examiner_pinned_hit"], c["examiner_pinned_limitations"]),
    }


def score_example(example: Example, text: str, weights: dict[str, float] = WEIGHTS) -> float:
    p = {k: v for k, v in parts(example, text).items() if v is not None}
    return round(sum(weights[k] * v for k, v in p.items()) / sum(weights[k] for k in p), 4)


def _describe(decision: frozenset[str] | None, grounds: list[dict]) -> str:
    if decision is None:
        return "no readable decision"
    if NO_REJECTION in decision:
        return "no rejection (allowable over the cited art)"
    out = []
    for g in grounds:
        refs = g.get("references") or []
        out.append(f"{g['statute']}" + (f" over {', '.join(refs)}" if refs else ""))
    return "rejected under " + "; ".join(out)


def _decision_feedback(example: Example, data: dict | None) -> list[str]:
    gold = example.target.decision
    gold_grounds = [g.model_dump() for g in example.target.grounds]
    pred = predicted(json.dumps(data)) if data is not None else None
    pred_grounds = [g for g in (data or {}).get("grounds") or [] if isinstance(g, dict)]
    lines = [f"Examiner's decision: {_describe(gold, gold_grounds)}.",
             f"Your decision: {_describe(pred, pred_grounds)}."]  # fmt: skip
    if pred is None:
        return lines
    if pred == gold:
        lines.append("The grounds match the examiner's.")
    elif NO_REJECTION in gold:
        lines.append("This is a false rejection: the examiner found the claim allowable. At "
                     "least one limitation is not shown by the cited art, or the formal "
                     "problem raised is not one the examiner saw.")  # fmt: skip
    elif NO_REJECTION in pred:
        lines.append("This is a false allowance: the examiner rejected the claim.")
    else:
        if "102" in gold and "102" not in pred and "103" in pred:
            lines.append("The examiner found every limitation in one reference (102, "
                         "anticipation), not obviousness."
                         + (" A second document in the input doesn't make it 103."
                            if len(example.input.prior_art) > 1 else ""))  # fmt: skip
        if "103" in gold and "103" not in pred and "102" in pred:
            lines.append("The examiner rejected for obviousness (103): no single reference "
                         "was relied on for every limitation as written.")  # fmt: skip
        if not gold & set(PRIOR_ART_STATUTES) and pred & set(PRIOR_ART_STATUTES):
            lines.append("The examiner made no prior-art rejection of this claim.")
        for s in ("112", "101"):
            if s in gold and s not in pred:
                lines.append(f"The examiner rejected under {s}, which comes from the claim's "
                             "own wording and needs no prior art.")  # fmt: skip
            if s in pred and s not in gold:
                lines.append(f"The examiner raised no {s} rejection for this claim.")
    for g in gold_grounds:
        mine = next((p for p in pred_grounds if p.get("statute") == g["statute"]), None)
        if mine and g["references"] and set(mine.get("references") or []) != set(g["references"]):
            yours = ", ".join(mine.get("references") or []) or "nothing"
            lines.append(f"For {g['statute']} the examiner relied on "
                         f"{', '.join(g['references'])}; you relied on {yours}.")  # fmt: skip
    reasons = (example.target.explanation or "").strip()
    if reasons:
        cut = reasons[:MAX_EXAMINER_CHARS] + ("…" if len(reasons) > MAX_EXAMINER_CHARS else "")
        lines.append(f'The examiner wrote: "{cut}"')
    return lines


def _citation_feedback(example: Example, data: dict) -> list[str]:
    """Each citation problem by ID, following ``eval.faithfulness.check``."""
    docs = example.input.document_ids()
    passages = {p.passage_id: p.text for d in example.input.prior_art for p in d.passages}
    lines = []
    for g in data.get("grounds") or []:
        missing = [r for r in g.get("references") or [] if r not in docs]
        if missing:
            lines.append(f"The {g.get('statute')} ground cites {', '.join(missing)}, which is "
                         "not a document in the input.")  # fmt: skip
    for i, m in enumerate(data.get("claim_mapping") or [], 1):
        doc, valid = m.get("document_id"), []
        if doc is not None and doc not in docs:
            lines.append(f"Limitation {i} names document {doc}, which is not in the input.")
        for pid in m.get("passage_ids") or []:
            if pid not in passages:
                lines.append(f"Limitation {i} cites passage {pid}, which is not in the input.")
            elif doc is None or not pid.startswith(f"{doc}:"):
                lines.append(f"Limitation {i} cites passage {pid}, which does not belong to "
                             f"document {doc}.")  # fmt: skip
            else:
                valid.append(pid)
                if word_coverage(m.get("limitation", ""), passages[pid]) < SUPPORT_FLOOR:
                    lines.append(f"Limitation {i} cites passage {pid}, which shares almost no "
                                 "words with the limitation.")  # fmt: skip
        if m.get("disclosed") and not valid:
            lines.append(f"Limitation {i} is marked disclosed without a valid passage.")
    return lines


def _status_feedback(example: Example, text: str) -> list[str]:
    if check(example, text)["supported_overclaimed"]:
        return ['The evidence status is "supported", but not every limitation is marked '
                "disclosed with a valid passage."]  # fmt: skip
    return []


def _agreement_feedback(example: Example, data: dict) -> list[str]:
    mine = {m.get("limitation"): m for m in data.get("claim_mapping") or []}
    lines = []
    for i, limitation in enumerate(example.input.limitations, 1):
        ref = next((r for r in example.target.claim_mapping if r.limitation == limitation), None)
        if ref is None or not (ref.disclosed and ref.passage_ids):
            continue
        m = mine.get(limitation)
        cited = set((m or {}).get("passage_ids") or [])
        if m and m.get("disclosed") and cited & set(ref.passage_ids):
            continue
        yours = (f"you cited {', '.join(sorted(cited)) or 'no passage'}"
                 if m and m.get("disclosed") else "you did not mark it disclosed")  # fmt: skip
        lines.append(f"Limitation {i}: the examiner cited {', '.join(ref.passage_ids)} of "
                     f"document {ref.document_id}; {yours}.")  # fmt: skip
    return lines


def feedback(example: Example, text: str, stage: str | None = None) -> str:
    """What to tell the optimizer about one output. ``stage`` is the pipeline stage the text
    is for; None gives everything."""
    try:
        data = json.loads(text)
        data = data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        data = None
    decision = _decision_feedback(example, data)
    if data is None:
        cut_off = ("The output was cut off before it was complete JSON, so it counts as no "
                   "decision. Keep the output short enough to finish.")  # fmt: skip
        return "\n".join([cut_off, *decision])
    citations = _citation_feedback(example, data)
    status = _status_feedback(example, text)
    agreement = _agreement_feedback(example, data)
    sections = {
        "parser": decision,
        "mapper": [*decision[:2], *citations, *agreement],
        "analyzer": [*decision, *status],
        None: [*decision, *citations, *status, *agreement],
    }[stage]
    if stage == "mapper" and not citations and not agreement:
        sections.append("No citation problem was found in the mapping.")
    return "\n".join(sections)


def stage_of(pred_name: str | None) -> str | None:
    """The pipeline stage a predictor name like ``mapper.predict`` belongs to."""
    head = (pred_name or "").split(".")[0]
    return head if head in STAGES else None


def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """The GEPA metric: a score, and feedback for the predictor being rewritten."""
    from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback

    text = feedback(gold.example, pred.text, stage_of(pred_name))
    return ScoreWithFeedback(score=score_example(gold.example, pred.text), feedback=text)


def balanced_sample(examples: list[Example], per_class: int, seed: int,
                    exclude_applications: set[str] = frozenset()) -> list[Example]:  # fmt: skip
    """``per_class`` examples for each decision class, one claim per application at most, so
    the mean score weighs the classes as macro-F1 does. An example with several grounds
    counts for the class it was drawn for."""
    rng = random.Random(seed)
    pool = sorted(examples, key=lambda e: e.example_id)
    rng.shuffle(pool)
    used = set(exclude_applications)
    out: list[Example] = []
    counts: Counter = Counter()
    # Rarest class first, so the common classes don't use up its applications.
    order = sorted(DECISION_CLASSES, key=lambda c: sum(c in e.target.decision for e in pool))
    for c in order:
        for e in pool:
            if counts[c] == per_class:
                break
            if c in e.target.decision and e.provenance.application_id not in used:
                used.add(e.provenance.application_id)
                out.append(e)
                counts[c] += 1
        assert counts[c] == per_class, f"only {counts[c]} examples for class {c}"
    return sorted(out, key=lambda e: e.example_id)

