"""Write the data the demo (demo/) reads: a sample of held-out claims with every variant's
output, and the benchmark tables.

For each sampled claim: the input the models saw, the examiner's decision and citations, and
each variant's output with its citations checked as patent_reasoning.eval.faithfulness does
(the passage exists, belongs to the cited document, and shares words with the limitation).

The sample is drawn from test and OOD with a fixed seed: the same number of claims per
decision class, at most two claims per application. No claim is picked by how any variant
did on it.

Writes ``<out>/index.json``, ``<out>/claims/<id>.json`` and ``<out>/results.json``.

Usage: uv run python scripts/build_demo_data.py A=configs/generation/<a>.yaml B=<b>.yaml ...
           [--per-class 14 6] [--out demo/public/data]
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from patent_reasoning.config import load_config
from patent_reasoning.data.claim_records import word_coverage
from patent_reasoning.eval.decision import predicted
from patent_reasoning.eval.faithfulness import SUPPORT_FLOOR
from patent_reasoning.schema import DECISION_CLASSES, Example

SPLITS = {"test": "Test", "ood_test": "OOD"}
MAX_EXAMINER_CHARS = 2400


def checked_output(example: Example, text: str) -> dict | None:
    """The output with each cited passage marked: ok, weak (no shared words), wrong_document
    or missing."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    passages = {p.passage_id: p.text for d in example.input.prior_art for p in d.passages}
    docs = example.input.document_ids()
    mapping = []
    for m in data.get("claim_mapping") or []:
        doc, cites = m.get("document_id"), []
        for pid in m.get("passage_ids") or []:
            if pid not in passages:
                status = "missing"
            elif doc is None or not pid.startswith(f"{doc}:"):
                status = "wrong_document"
            elif word_coverage(m.get("limitation", ""), passages[pid]) < SUPPORT_FLOOR:
                status = "weak"
            else:
                status = "ok"
            cites.append({"id": pid, "status": status})
        mapping.append({"limitation": m.get("limitation", ""),
                        "disclosed": bool(m.get("disclosed")), "document_id": doc,
                        "document_known": doc is None or doc in docs,
                        "passages": cites})  # fmt: skip
    return {
        "grounds": [{"statute": g.get("statute"), "references": g.get("references") or []}
                    for g in data.get("grounds") or []],
        "mapping": mapping,
        "explanation": data.get("explanation"),
        "evidence_status": data.get("evidence_status"),
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variants", nargs="+", help="<label>=<generation config>")
    parser.add_argument("--per-class", type=int, nargs=2, default=[14, 6],
                        help="claims per decision class from test and from OOD")  # fmt: skip
    parser.add_argument("--out", default="demo/public/data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cfgs = {label: load_config(path)
            for label, path in (v.split("=", 1) for v in args.variants)}  # fmt: skip
    out = Path(args.out)
    (out / "claims").mkdir(parents=True, exist_ok=True)
    for old in (out / "claims").glob("*.json"):
        old.unlink()

    index = []
    for (split, split_name), per_class in zip(SPLITS.items(), args.per_class, strict=True):
        splits_dir = Path(next(iter(cfgs.values())).params["splits_dir"])
        examples = [Example.model_validate_json(line)
                    for line in open(splits_dir / f"{split}.jsonl")]  # fmt: skip
        rows = {label: {r["example_id"]: r for r in
                        map(json.loads, open(Path(cfg.params["out_dir"]) / f"{split}.jsonl"))}
                for label, cfg in cfgs.items()}  # fmt: skip

        rng = random.Random(args.seed)
        order = examples[:]
        rng.shuffle(order)
        taken, per_app = [], Counter()
        for c in DECISION_CLASSES:
            n = 0
            for e in order:
                if n == per_class:
                    break
                app = e.provenance.application_id
                # The class is the claim's first ground; a claim shows passages if it can.
                first = sorted(e.target.decision, key=DECISION_CLASSES.index)[0]
                if first != c or per_app[app] >= 2 or e in taken:
                    continue
                if c not in ("112", "101") and not e.input.passage_ids():
                    continue
                taken.append(e)
                per_app[app] += 1
                n += 1

        for e in taken:
            slug = e.example_id.replace(":", "-")
            gold = sorted(e.target.decision, key=DECISION_CLASSES.index)
            variants, right = {}, {}
            for label in cfgs:
                row = rows[label][e.example_id]
                pred = predicted(row["text"])
                right[label] = pred == e.target.decision
                variants[label] = {
                    "output": checked_output(e, row["text"]),
                    "decision": sorted(pred, key=DECISION_CLASSES.index) if pred else None,
                    "right": right[label],
                    "seconds": row.get("seconds"),
                    "completion_tokens": row["completion_tokens"],
                }
            examiner_text = e.provenance.examiner_text.strip()
            claim = {
                "id": slug,
                "split": split_name,
                "application": e.provenance.application_id,
                "art_unit": e.provenance.art_unit,
                "mail_date": e.provenance.mail_date,
                "claim": e.input.claim.model_dump(),
                "limitations": e.input.limitations,
                "parent_claims": [c.model_dump() for c in e.input.parent_claims],
                "prior_art": [d.model_dump() for d in e.input.prior_art],
                "examiner": {
                    "decision": gold,
                    "grounds": [g.model_dump() for g in e.target.grounds],
                    "mapping": [m.model_dump() for m in e.target.claim_mapping],
                    "text": examiner_text[:MAX_EXAMINER_CHARS],
                    "text_cut": len(examiner_text) > MAX_EXAMINER_CHARS,
                    "source": e.provenance.explanation_source,
                },
                "variants": variants,
            }
            (out / "claims" / f"{slug}.json").write_text(json.dumps(claim, ensure_ascii=False))
            index.append({
                "id": slug, "split": split_name, "application": e.provenance.application_id,
                "art_unit": e.provenance.art_unit, "year": e.provenance.mail_date[:4],
                "number": e.input.claim.number, "preview": e.input.claim.text.strip()[:220],
                "decision": gold, "right": right,
                "documents": len(e.input.prior_art), "passages": len(e.input.passage_ids()),
            })  # fmt: skip
        print(split, len(taken), "claims")

    random.Random(args.seed).shuffle(index)  # the list mixes sets and decisions
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False))
    results = Path("docs/results")
    bench = json.loads((results / "benchmark.json").read_text())
    ablations = json.loads((results / "ablations.json").read_text())
    keep = ("macro_f1", "exact_match", "false_rejection_rate", "false_allowance_rate",
            "citation_precision", "unsupported_assertion_rate", "f1", "support",
            "prompt_tokens_per_claim", "completion_tokens_per_claim")  # fmt: skip
    (out / "results.json").write_text(json.dumps({
        "benchmark": {
            SPLITS[s]: {
                "examples": bench[s]["examples"], "applications": bench[s]["applications"],
                "variants": {k: {m: v[m] for m in keep} for k, v in bench[s]["variants"].items()},
                "agreement": bench[s]["agreement"],
            } for s in SPLITS},
        "evidence": {
            model: {cond: v["macro_f1"]
                    for cond, v in ablations[f"evidence_{model}"]["val"]["variants"].items()}
            for model in ("base", "sft", "dpo")},
        "latency": json.loads((results / "latency.json").read_text()),
    }))  # fmt: skip
    size = sum(f.stat().st_size for f in out.rglob("*.json"))
    print(f"{len(index)} claims, {size / 1e6:.1f} MB in {out}")


if __name__ == "__main__":
    main()
