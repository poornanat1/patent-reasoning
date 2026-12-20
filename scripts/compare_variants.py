"""Compare variants on the same claims: one table per split, and every pair head to head.

Reads the generations of each variant (scripts/generate.py or scripts/run_program.py) and
scores them with the checks scripts/score.py uses. For every pair of variants it adds:

- the paired bootstrap of the macro-F1 difference (applications resampled);
- how the two split the claims: both decisions exactly right, only one, neither. The share
  where either is right is what a perfect chooser between the two would score.

Usage: uv run python scripts/compare_variants.py configs/generation/<a>.yaml <b>.yaml ...
           --splits val test ood_test --out docs/results/comparison.json
"""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from patent_reasoning.config import load_config
from patent_reasoning.eval.decision import bootstrap, metrics, paired_bootstrap, predicted
from patent_reasoning.eval.faithfulness import check, score
from patent_reasoning.schema import Example


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--splits", nargs="+", default=["val"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfgs = [load_config(c) for c in args.configs]

    report = {}
    for split in args.splits:
        split_file = Path(cfgs[0].params["splits_dir"]) / f"{split}.jsonl"
        examples = [Example.model_validate_json(line) for line in open(split_file)]
        gold = [e.target.decision for e in examples]
        apps = [e.provenance.application_id for e in examples]
        variants, preds = {}, {}
        for cfg in cfgs:
            path = Path(cfg.params["out_dir"]) / f"{split}.jsonl"
            if not path.exists():
                continue
            rows = {r["example_id"]: r for r in map(json.loads, open(path))}
            assert len(rows) == len(examples), f"{cfg.name} {split}: {len(rows)} rows"
            pred = [predicted(rows[e.example_id]["text"]) for e in examples]
            counts = Counter()
            for e in examples:
                counts += check(e, rows[e.example_id]["text"])
            m = metrics(gold, pred)
            f = score(counts)
            preds[cfg.name] = pred
            variants[cfg.name] = {
                "macro_f1": m["macro_f1"],
                "macro_f1_ci95": bootstrap(gold, pred, apps),
                "exact_match": m["exact_match"],
                "false_rejection_rate": m["false_rejection_rate"],
                "false_allowance_rate": m["false_allowance_rate"],
                "unreadable_rate": m["unreadable_rate"],
                "f1": {c: v["f1"] for c, v in m["per_class"].items()},
                "predicted": {c: v["predicted"] for c, v in m["per_class"].items()},
                "citation_precision": f["citation_precision"],
                "examiner_pin_recall": f["examiner_pin_recall"],
                "support_overclaim_rate": f["support_overclaim_rate"],
                "prompt_tokens_per_claim": round(
                    sum(r["prompt_tokens"] for r in rows.values()) / len(rows)),
                "completion_tokens_per_claim": round(
                    sum(r["completion_tokens"] for r in rows.values()) / len(rows)),
            }  # fmt: skip
        pairs = {}
        for a, b in combinations(preds, 2):
            both = list(zip([p == g for p, g in zip(preds[a], gold, strict=True)],
                            [p == g for p, g in zip(preds[b], gold, strict=True)], strict=True))
            n = len(gold)
            pairs[f"{b} vs {a}"] = {
                "macro_f1": paired_bootstrap(gold, preds[a], preds[b], apps),
                "both_right": round(sum(x and y for x, y in both) / n, 4),
                f"only_{a}": round(sum(x and not y for x, y in both) / n, 4),
                f"only_{b}": round(sum(y and not x for x, y in both) / n, 4),
                "either_right": round(sum(x or y for x, y in both) / n, 4),
                "same_decision": round(
                    sum(x == y for x, y in zip(preds[a], preds[b], strict=True)) / n, 4),
            }  # fmt: skip
        report[split] = {"examples": len(examples), "variants": variants, "pairs": pairs}
        for name, v in variants.items():
            print(split, name, v["macro_f1"], v["macro_f1_ci95"])

    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
