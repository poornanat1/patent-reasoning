"""Write validation sets whose evidence differs from the one every experiment uses.

The claim, the cited documents and the reference decision stay the same. Only the passages
shown to the model change:

- ``retrieved``: BM25 only. The examiner's pin cites are not used to pick passages.
- ``half``: the primary selection (examiner-cited pool, then BM25) at half the budget.
- ``no_passages``: the documents are listed with their titles and no text.
- ``swapped_text``: every passage keeps its ID and its place, and its text is replaced by
  a passage from another application's prior art.

Passages the reference mapping or the examiner's pin cites name are dropped from them when
the model no longer sees them, so each example still validates. Writes
``<out_dir>/<condition>/val.jsonl``; a generation config reads it through ``splits_dir``.

Usage: uv run python scripts/build_evidence_ablation.py [--split val]
"""

import argparse
import json
import random
from pathlib import Path

from patent_reasoning.config import load_config
from patent_reasoning.data.evidence import (
    Budget,
    PassageRecord,
    claim_query,
    select_passages,
    terms,
)
from patent_reasoning.schema import Example

CONDITIONS = ("retrieved", "half", "no_passages", "swapped_text")


def with_passages(example: dict, documents: dict[str, dict], keep: set[str]) -> dict:
    """``example`` showing only the passages in ``keep``."""
    out = json.loads(json.dumps(example))
    for doc in out["input"]["prior_art"]:
        doc["passages"] = [
            {"passage_id": p["passage_id"], "locator": p["locator"], "text": p["text"]}
            for p in documents[doc["document_id"]]["passages"]
            if p["passage_id"] in keep
        ]
    for m in out["target"]["claim_mapping"]:
        m["passage_ids"] = [x for x in m["passage_ids"] if x in keep]
    for cite in out["provenance"]["pin_cites"]:
        cite["resolved_passage_ids"] = [x for x in cite["resolved_passage_ids"] if x in keep]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val")
    parser.add_argument("--splits-dir", default="data/processed/splits")
    parser.add_argument("--evidence", default="configs/evidence.yaml")
    parser.add_argument("--out-dir", default="data/interim/evidence_ablation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    p = load_config(args.evidence).params

    examples = [json.loads(line) for line in open(Path(args.splits_dir) / f"{args.split}.jsonl")]
    ids = {e["example_id"] for e in examples}
    needed = {d["document_id"] for e in examples for d in e["input"]["prior_art"]}
    documents = {}
    for line in open(Path(p["out_dir"]) / "documents.jsonl"):
        if line[17:line.index('"', 17)] in needed:  # {"document_id": "<id>", ...
            doc = json.loads(line)
            documents[doc["document_id"]] = doc
    assert set(documents) == needed, "documents.jsonl is not the build these splits came from"
    retrieval = {x["example_id"]: x
                 for x in map(json.loads, open(Path(p["out_dir"]) / "retrieval.jsonl"))
                 if x["example_id"] in ids}  # fmt: skip
    cited_pool = {f["office_action_id"]: frozenset(f.get("cited_passages", []))
                  for f in map(json.loads, open(p["claim_funnel"]))}  # fmt: skip
    full, half = Budget(**p["budget"]), Budget(**{
        **p["budget"], "max_tokens": p["budget"]["max_tokens"] // 2,
        "max_passages": p["budget"]["max_passages"] // 2})  # fmt: skip

    def selection(e: dict, budget: Budget) -> set[str]:
        inp = e["input"]
        docs = {d["document_id"]: [PassageRecord(**x)
                                   for x in documents[d["document_id"]]["passages"]]
                for d in inp["prior_art"] if documents[d["document_id"]]["passages"]}  # fmt: skip
        query = claim_query(inp["claim"]["text"], [c["text"] for c in inp["parent_claims"]],
                            budget.claim_weight)  # fmt: skip
        pool = cited_pool.get(e["provenance"]["office_action_id"], frozenset())
        return set(select_passages(query, docs, budget, [terms(x) for x in inp["limitations"]],
                                   pool).passage_ids)  # fmt: skip

    # Donor texts for swapped_text: passages shown to claims of other applications.
    rng = random.Random(args.seed)
    donors: dict[str, list[str]] = {}
    for e in examples:
        texts = [x["text"] for d in e["input"]["prior_art"] for x in d["passages"]]
        donors.setdefault(e["provenance"]["application_id"], []).extend(texts)
    apps = sorted(a for a, texts in donors.items() if texts)

    out = {c: [] for c in CONDITIONS}
    reproduced = 0
    for e in examples:
        shown = {x["passage_id"] for d in e["input"]["prior_art"] for x in d["passages"]}
        reproduced += selection(e, full) == shown
        out["retrieved"].append(
            with_passages(e, documents, set(retrieval[e["example_id"]]["retrieved_passage_ids"])))
        out["half"].append(with_passages(e, documents, selection(e, half)))
        out["no_passages"].append(with_passages(e, documents, set()))
        swapped = json.loads(json.dumps(e))
        app = e["provenance"]["application_id"]
        for doc in swapped["input"]["prior_art"]:
            for passage in doc["passages"]:
                passage["text"] = rng.choice(donors[rng.choice([a for a in apps if a != app])])
        out["swapped_text"].append(swapped)
    # The full-budget selection is rerun here as a check that this script selects as the
    # dataset build did.
    print(f"{reproduced}/{len(examples)} primary selections reproduced")
    assert reproduced == len(examples)

    summary = {}
    for condition, rows in out.items():
        path = Path(args.out_dir) / condition / f"{args.split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for row in rows:
                row["provenance"]["evidence_condition"] = (
                    "retrieved" if condition == "retrieved" else "action_cited")
                f.write(Example.model_validate(row).model_dump_json() + "\n")
        shown = [sum(len(d["passages"]) for d in r["input"]["prior_art"]) for r in rows]
        same = sum(
            {x["passage_id"] for d in r["input"]["prior_art"] for x in d["passages"]}
            == {x["passage_id"] for d in e["input"]["prior_art"] for x in d["passages"]}
            for r, e in zip(rows, examples, strict=True))  # fmt: skip
        gold = [set(retrieval[r["example_id"]]["gold_passage_ids"]) for r in rows]
        have = [g & {x["passage_id"] for d in r["input"]["prior_art"] for x in d["passages"]}
                for g, r in zip(gold, rows, strict=True)]  # fmt: skip
        summary[condition] = {
            "examples": len(rows),
            "passages_per_example": round(sum(shown) / len(rows), 2),
            "same_passages_as_primary": same,
            "examples_with_pin_cites": sum(bool(g) for g in gold),
            "pin_cited_passages_shown": round(
                sum(len(h) for h in have) / max(1, sum(len(g) for g in gold)), 4),
        }
    (Path(args.out_dir) / f"{args.split}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
