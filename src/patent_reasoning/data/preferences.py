"""Preference pairs for DPO, built from SFT examples.

The chosen output is the example's SFT target (``train.sft_records.target``), so DPO starts
from exactly what SFT learned. Examples SFT excludes give no pairs, with one exception: a
rejection whose mapping covers some limitations but not all is the chosen side of an
``overconfident_support`` pair, the only place the model sees an honest "partially
supported". A rejection with no mapped limitation at all gives no pairs, since an empty
mapping can mean the examiner cited nothing or that extraction missed the citations.

Both sides of every pair have a mapping the generation grammar allows (empty, or one entry
per input limitation, in order), so no pair asks for an output the model can't write.

There are two kinds of rejected output. A programmatic corruption is a valid
``ModelOutput`` that only cites documents and passages present in the input, so the pair
differs in substance, not in format:

- ``citation_corruption``: a mapped limitation cites a different passage of the input,
  one that holds under ``SUPPORT_FLOOR`` of the limitation's content words, where the
  examiner's passage holds at least that. A random other passage is too often as good as
  the examiner's (the pair audit found 4 of 14 such swaps ambiguous).
- ``unsupported_rejection``: the same rejection, but asserting disclosure with no passages
- ``false_rejection``: an allowable claim rejected under 102 over the main cited
  reference, with every limitation "disclosed" by its best-matching passage
- ``overconfident_support``: a partly mapped rejection, with the unmapped limitations
  marked "no cited passage discloses it", against the same output claiming "supported".
  Only the status differs. Inventing citations for the unmapped limitations made a
  rejected side that was often right (7 of 14 audited).
- ``false_allowance``: a rejected claim allowed, with every limitation "not disclosed"
  (the counterweight to ``false_rejection``, so DPO doesn't just learn to reject)

These are templates, never treated as text anyone wrote. The other kind is the SFT model's
own output, when it is wrong (``model_pairs``): its explanations read like the chosen
ones, so the pair can't be told apart by style, and its errors are the ones it actually
makes:

- ``model_wrong_ground``: rejects on different grounds (a 102 called a 103, a missed 112).
  Not when the examiner rejected under "102 or, in the alternative, 103" over one
  reference and the model gave one of the two: nothing in the input says an examiner
  will hedge.
- ``model_false_rejection``: rejects an allowable claim
- ``model_false_allowance``: allows a rejected claim
- ``model_outside_input``: the right decision, citing a document or passage not in the
  input
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from patent_reasoning.data.claim_records import word_coverage
from patent_reasoning.eval.faithfulness import SUPPORT_FLOOR
from patent_reasoning.model.output import parse
from patent_reasoning.schema import (
    NO_REJECTION,
    PRIOR_ART_STATUTES,
    Example,
    Ground,
    LimitationMapping,
    ModelOutput,
)
from patent_reasoning.train.sft_records import target as sft_target

PAIR_TYPES = (
    "citation_corruption",
    "unsupported_rejection",
    "false_rejection",
    "overconfident_support",
    "false_allowance",
)
MODEL_PAIR_TYPES = (
    "model_wrong_ground",
    "model_false_rejection",
    "model_false_allowance",
    "model_outside_input",
)


@dataclass
class Pair:
    pair_id: str
    example_id: str
    split: str
    type: str
    example: Example
    chosen: ModelOutput
    rejected: ModelOutput

    def to_dict(self) -> dict:
        return {
            "pair_id": self.pair_id,
            "example_id": self.example_id,
            "split": self.split,
            "type": self.type,
            "input": self.example.input.model_dump(),
            "chosen": self.chosen.model_dump(),
            "rejected": self.rejected.model_dump(),
        }


def _pick(options: list[str], key: str) -> str:
    """Deterministic choice keyed by a string."""
    return min(options, key=lambda o: hashlib.sha256(f"{key}:{o}".encode()).hexdigest())


def _passages(example: Example) -> dict[str, list[tuple[str, str]]]:
    """Document ID -> [(passage ID, text)] of the input."""
    return {d.document_id: [(p.passage_id, p.text) for p in d.passages]
            for d in example.input.prior_art if d.passages}  # fmt: skip


def _best_passage(limitation: str, passages: dict[str, list[tuple[str, str]]]) -> tuple[str, str]:
    """(document ID, passage ID) of the passage that best covers the limitation's words."""
    scored = [(word_coverage(limitation, text), doc, pid)
              for doc, ps in passages.items() for pid, text in ps]  # fmt: skip
    _, doc, pid = max(scored, key=lambda s: (s[0], s[2]))
    return doc, pid


def _has_art(example: Example) -> bool:
    return any(g.statute in PRIOR_ART_STATUTES for g in example.target.grounds)


def citation_corruption(example: Example) -> ModelOutput | None:
    target = example.target
    if not _has_art(example):
        return None
    passages = _passages(example)
    text = {pid: t for ps in passages.values() for pid, t in ps}
    cited = {p for m in target.claim_mapping for p in m.passage_ids}
    for victim in target.claim_mapping:
        if not victim.passage_ids:
            continue
        best = max(word_coverage(victim.limitation, text[p]) for p in victim.passage_ids)
        if best < SUPPORT_FLOOR:
            continue
        weak = [(doc, pid) for doc, ps in passages.items() for pid, t in ps
                if pid not in cited
                and word_coverage(victim.limitation, t) < SUPPORT_FLOOR]  # fmt: skip
        same_doc = [pid for doc, pid in weak if doc == victim.document_id]
        if same_doc:
            doc, pid = victim.document_id, _pick(same_doc, example.example_id)
        elif weak:
            doc, pid = min(weak)
        else:
            continue
        corrupted = victim.model_copy(update={"document_id": doc, "passage_ids": [pid]})
        mapping = [corrupted if m is victim else m for m in target.claim_mapping]
        return target.model_copy(update={"claim_mapping": mapping})
    return None


def unsupported_rejection(example: Example) -> ModelOutput | None:
    target = example.target
    if not _has_art(example) or not any(m.passage_ids for m in target.claim_mapping):
        return None
    mapping = [m.model_copy(update={"passage_ids": []}) for m in target.claim_mapping]
    return target.model_copy(update={"claim_mapping": mapping, "evidence_status": "supported"})


def false_rejection(example: Example, limitations: list[str]) -> ModelOutput | None:
    if example.target.grounds or not limitations:
        return None
    passages = _passages(example)
    if not passages:
        return None
    main = max(passages, key=lambda d: (len(passages[d]), d))
    mapping, locators = [], []
    for lim in limitations:
        _, pid = _best_passage(lim, {main: passages[main]})
        mapping.append(LimitationMapping(limitation=lim, disclosed=True, document_id=main,
                                         passage_ids=[pid]))  # fmt: skip
        locators.append(pid.split(":", 1)[1])
    n = example.input.claim.number
    explanation = (f"Claim {n} is anticipated by {main}, which discloses each limitation "
                   f"(passages {', '.join(locators)}).")  # fmt: skip
    return ModelOutput(grounds=[Ground(statute="102", references=[main])], claim_mapping=mapping,
                       explanation=explanation, evidence_status="supported")  # fmt: skip


def complete(example: Example) -> ModelOutput | None:
    """A partly mapped rejection as the grammar allows it: one entry per input limitation,
    in order, the unmapped ones marked "no cited passage discloses it"."""
    target = example.target
    mapped = {m.limitation: m for m in target.claim_mapping}
    limitations = example.input.limitations
    if not mapped or not set(mapped) < set(limitations):
        return None
    mapping = [mapped.get(lim) or LimitationMapping(limitation=lim, disclosed=False)
               for lim in limitations]  # fmt: skip
    return target.model_copy(update={"claim_mapping": mapping})


def overconfident_support(good: ModelOutput) -> ModelOutput | None:
    """The same output claiming full support, when a limitation has no cited passage."""
    if good.evidence_status != "partially_supported":
        return None
    return good.model_copy(update={"evidence_status": "supported"})


def false_allowance(example: Example, limitations: list[str]) -> ModelOutput | None:
    if not _has_art(example) or not limitations:
        return None
    n = example.input.claim.number
    return ModelOutput(
        grounds=[],
        claim_mapping=[LimitationMapping(limitation=lim, disclosed=False) for lim in limitations],
        explanation=f"The cited art does not disclose or suggest the limitations of claim {n}.",
        evidence_status="not_applicable",
    )


def grounded_in_input(example: Example, output: ModelOutput) -> bool:
    docs, passages = example.input.document_ids(), example.input.passage_ids()
    refs = {r for g in output.grounds for r in g.references}
    used = {p for m in output.claim_mapping for p in m.passage_ids}
    mapped_docs = {m.document_id for m in output.claim_mapping if m.document_id}
    return refs <= docs and mapped_docs <= docs and used <= passages


def chosen(example: Example) -> tuple[ModelOutput | None, bool]:
    """The chosen output, and whether it may only be the chosen side of an
    ``overconfident_support`` pair (a partly mapped rejection SFT excluded)."""
    t, reason = sft_target(example)
    if t is not None:
        return t, False
    if reason != "art_mapping_partial" or example.target.explanation is None:
        return None, False
    if example.target.evidence_status != "partially_supported":
        return None, False
    completed = complete(example)
    return (completed, True) if completed is not None else (None, False)


def make_pairs(example: Example, split: str, limitations: list[str]) -> list[Pair]:
    """All applicable programmatic pairs for one example. ``limitations`` is the claim's own
    limitations (from its claim record)."""
    good, partial_only = chosen(example)
    if good is None:
        return []
    builders = {
        "citation_corruption": lambda: citation_corruption(example),
        "unsupported_rejection": lambda: unsupported_rejection(example),
        "false_rejection": lambda: false_rejection(example, limitations),
        "overconfident_support": lambda: overconfident_support(good),
        "false_allowance": lambda: false_allowance(example, limitations),
    }
    if partial_only:
        builders = {"overconfident_support": builders["overconfident_support"]}
    pairs = []
    for kind, build in builders.items():
        rejected = build()
        if rejected is None or rejected == good:
            continue
        if not grounded_in_input(example, rejected):
            raise ValueError(f"{kind} for {example.example_id} cites outside the input")
        pairs.append(Pair(f"{example.example_id}:{kind}", example.example_id, split, kind,
                          example, good, rejected))  # fmt: skip
    return pairs


def alternative_grounds(output: ModelOutput) -> bool:
    """A "102 or, in the alternative, 103" rejection: both grounds over one same reference."""
    refs = {g.statute: g.references for g in output.grounds if g.statute in PRIOR_ART_STATUTES}
    return len(refs) == 2 and refs["102"] == refs["103"] and len(refs["102"]) == 1


def model_error(example: Example, good: ModelOutput, output: ModelOutput) -> str | None:
    """The model pair type ``output`` makes against ``good``, or None if it isn't wrong, or
    is wrong in a way the input can't settle."""
    if output.decision != good.decision:
        hedged = good.decision - output.decision
        if (
            alternative_grounds(good)
            and output.decision < good.decision
            and (hedged in ({"102"}, {"103"}))
        ):
            return None
        if good.decision == {NO_REJECTION}:
            return "model_false_rejection"
        if output.decision == {NO_REJECTION}:
            return "model_false_allowance"
        return "model_wrong_ground"
    return None if grounded_in_input(example, output) else "model_outside_input"


def model_pairs(example: Example, split: str, texts: list[str]) -> list[Pair]:
    """At most one pair from the SFT model's outputs for ``example`` (greedy, or several
    samples): the first wrong one that parses, a wrong decision before an outside
    citation. Only examples SFT trained on (or would have) give model pairs."""
    good, partial_only = chosen(example)
    if good is None or partial_only:
        return []
    wrong = []
    for text in texts:
        output = parse(text).output
        if output is None or (kind := model_error(example, good, output)) is None:
            continue
        wrong.append((kind == "model_outside_input", kind, output))
    if not wrong:
        return []
    _, kind, output = min(wrong, key=lambda w: w[0])
    return [Pair(f"{example.example_id}:{kind}", example.example_id, split, kind, example,
                 good, output)]  # fmt: skip


def _order(pair_id: str) -> str:
    return hashlib.sha256(pair_id.encode()).hexdigest()


def select(pairs: list[Pair], quotas: dict[str, int]) -> list[Pair]:
    """Keep up to ``quotas[type]`` pairs of each type (types not named are dropped), in a
    fixed hash order. Scarce types choose first, and a pair from an example already chosen
    is taken only when no unused example is left, so the kept pairs spread over as many
    examples as possible. A type short of its quota keeps all it has."""
    by_type: dict[str, list[Pair]] = {}
    for pair in pairs:
        if pair.type in quotas:
            by_type.setdefault(pair.type, []).append(pair)
    used, kept = set(), []
    for kind in sorted(by_type, key=lambda k: (len(by_type[k]), k)):
        ranked = sorted(by_type[kind], key=lambda p: (p.example_id in used, _order(p.pair_id)))
        take = ranked[: quotas[kind]]
        used |= {p.example_id for p in take}
        kept += take
    return sorted(kept, key=lambda p: _order(p.pair_id))
