"""The final benchmark: every variant on the same claims, with intervals and paired tests.

Reads the generations of each variant and, per split, writes:

- ``variants``: each metric with its 95% interval (applications resampled, as
  patent_reasoning.eval.decision does; the same 1,000 resamples for every variant and pair,
  so these agree with scripts/score.py and scripts/compare_variants.py);
- ``pairs``: for every two variants, the paired difference in macro-F1 and in whole-decision
  accuracy with intervals, a two-sided bootstrap p-value and its Holm correction over the
  pairs of the split, an exact McNemar test on whole decisions, and which gold classes each
  one gets right where the other does not;
- ``agreement``: how many variants get each claim right.

A variant written ``<config>@<name>`` is that config run with scripts/run_program.py's
``--evidence <name>`` or ``--as <name>``: its outputs are in ``<out_dir>_<name>``, and for an
evidence condition its citations are checked against the passages that condition showed.
``--key`` puts the report under that key of the output file and keeps the file's other keys.

Usage: uv run python scripts/benchmark.py A=configs/generation/<a>.yaml B=<b>.yaml ...
           --splits val test ood_test --out docs/results/benchmark.json [--key <name>]
"""

import argparse
import json
import random
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from patent_reasoning.config import load_config
from patent_reasoning.eval.decision import _resample, metrics, predicted
from patent_reasoning.eval.faithfulness import check, score
from patent_reasoning.schema import DECISION_CLASSES, NO_REJECTION, Example

RESAMPLES = 1000
RATES = {  # name: (numerator count, denominator count) in faithfulness.check
    "citation_precision": ("passages_supporting", "passages_cited"),
    "unsupported_assertion_rate": ("disclosed_without_valid_passage", "limitations_disclosed"),
    "support_overclaim_rate": ("supported_overclaimed", "supported_claimed"),
    "examiner_pin_recall": ("examiner_pinned_hit", "examiner_pinned_limitations"),
}


def interval(values: np.ndarray) -> list[float]:
    v = np.sort(values)
    return [round(float(v[int(0.025 * len(v))]), 4), round(float(v[int(0.975 * len(v)) - 1]), 4)]


def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(num, den, out=np.zeros(len(num)), where=den > 0)


class Scored:
    """One variant on one split: per-example indicators, so any resample is a matrix product."""

    def __init__(self, examples: list[Example], rows: dict[str, dict]):
        gold = [e.target.decision for e in examples]
        self.pred = [predicted(rows[e.example_id]["text"]) for e in examples]
        self.point = metrics(gold, self.pred)
        ind = {}
        for c in DECISION_CLASSES:
            g = np.array([c in x for x in gold])
            p = np.array([x is not None and c in x for x in self.pred])
            ind[c] = (g & p, ~g & p, g & ~p)
        self.classes = ind
        self.right = np.array([g == p for g, p in zip(gold, self.pred, strict=True)])
        allowable = np.array([NO_REJECTION in g for g in gold])
        read = np.array([p is not None for p in self.pred])
        self.rejects = ~ind[NO_REJECTION][0] & allowable & read, allowable
        self.allows = ind[NO_REJECTION][1], ~allowable
        counts = [check(e, rows[e.example_id]["text"]) for e in examples]
        self.faith = score(sum(counts, Counter()))
        self.counts = {k: np.array([c[k] for c in counts], dtype=float)
                       for pair in RATES.values() for k in pair}  # fmt: skip
        self.tokens = {k: round(sum(r[k] for r in rows.values()) / len(rows))
                       for k in ("prompt_tokens", "completion_tokens")}  # fmt: skip

    def class_f1(self, w: np.ndarray, present: list[str]) -> dict[str, np.ndarray]:
        out = {}
        for c in present:
            tp, fp, fn = (w @ x for x in self.classes[c])
            out[c] = ratio(2 * tp, 2 * tp + fp + fn)
        return out

    def macro_f1(self, w: np.ndarray, present: list[str]) -> np.ndarray:
        return sum(self.class_f1(w, present).values()) / len(present)


def mcnemar(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar p-value on the discordant claims."""
    n, k = only_a + only_b, min(only_a, only_b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    out, running = {}, 0.0
    for rank, (name, p) in enumerate(sorted(pvalues.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, p * (len(pvalues) - rank)))
        out[name] = round(running, 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variants", nargs="+", help="<label>=<generation config>")
    parser.add_argument("--splits", nargs="+", default=["val", "test", "ood_test"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--key")
    args = parser.parse_args()
    cfgs = {}
    for label, path in (v.split("=", 1) for v in args.variants):
        path, _, name = path.partition("@")
        cfgs[label] = cfg = load_config(path)
        if name:
            cfg.params["out_dir"] += f"_{name}"
            ablated = Path("data/interim/evidence_ablation") / name
            cfg.params["shown"] = str(ablated) if ablated.exists() else None

    report = {}
    for split in args.splits:
        first = next(iter(cfgs.values()))
        split_file = Path(first.params["splits_dir"]) / f"{split}.jsonl"
        examples = [Example.model_validate_json(line) for line in open(split_file)]
        gold = [e.target.decision for e in examples]
        apps = [e.provenance.application_id for e in examples]
        present = [c for c in DECISION_CLASSES if any(c in g for g in gold)]
        rng = random.Random(0)
        w = np.zeros((RESAMPLES, len(examples)))
        for b in range(RESAMPLES):
            np.add.at(w[b], _resample(apps, rng), 1)

        scored, variants = {}, {}
        for label, cfg in cfgs.items():
            path = Path(cfg.params["out_dir"]) / f"{split}.jsonl"
            rows = {r["example_id"]: r for r in map(json.loads, open(path))}
            assert len(rows) == len(examples), f"{cfg.name} {split}: {len(rows)} rows"
            shown = examples
            if cfg.params.get("shown"):
                shown = [Example.model_validate_json(line)
                         for line in open(Path(cfg.params["shown"]) / f"{split}.jsonl")]
                assert [e.example_id for e in shown] == [e.example_id for e in examples]
            s = scored[label] = Scored(shown, rows)
            m, f1 = s.point, s.class_f1(w, present)
            variants[label] = {
                "config": cfg.name,
                "out_dir": cfg.params["out_dir"],
                "macro_f1": [m["macro_f1"], *interval(s.macro_f1(w, present))],
                "exact_match": [m["exact_match"], *interval(w @ s.right / w.sum(1))],
                "false_rejection_rate": [m["false_rejection_rate"],
                                         *interval(ratio(w @ s.rejects[0], w @ s.rejects[1]))],
                "false_allowance_rate": [m["false_allowance_rate"],
                                         *interval(ratio(w @ s.allows[0], w @ s.allows[1]))],
                "unreadable_rate": m["unreadable_rate"],
                "f1": {c: [m["per_class"][c]["f1"], *interval(f1[c])] for c in present},
                "support": {c: m["per_class"][c]["support"] for c in present},
                "predicted": {c: m["per_class"][c]["predicted"] for c in present},
                **{name: [s.faith[name], *interval(ratio(w @ s.counts[num], w @ s.counts[den]))]
                   for name, (num, den) in RATES.items()},
                "prompt_tokens_per_claim": s.tokens["prompt_tokens"],
                "completion_tokens_per_claim": s.tokens["completion_tokens"],
            }  # fmt: skip
            print(split, label, variants[label]["macro_f1"])

        pairs, pvalues = {}, {}
        for a, b in combinations(scored, 2):
            sa, sb = scored[a], scored[b]
            diff = sb.macro_f1(w, present) - sa.macro_f1(w, present)
            pvalues[f"{b} - {a}"] = max(
                1 / RESAMPLES, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
            only_a, only_b = sa.right & ~sb.right, sb.right & ~sa.right
            acc = w @ (sb.right.astype(float) - sa.right) / w.sum(1)
            pairs[f"{b} - {a}"] = {
                "macro_f1": [round(sb.point["macro_f1"] - sa.point["macro_f1"], 4),
                             *interval(diff)],
                "exact_match": [round(sb.point["exact_match"] - sa.point["exact_match"], 4),
                                *interval(acc)],
                "both_right": int((sa.right & sb.right).sum()),
                f"only_{a}": int(only_a.sum()),
                f"only_{b}": int(only_b.sum()),
                "neither": int((~sa.right & ~sb.right).sum()),
                "mcnemar_p": float(f"{mcnemar(int(only_a.sum()), int(only_b.sum())):.3g}"),
                "same_decision": round(
                    sum(x == y for x, y in zip(sa.pred, sb.pred, strict=True)) / len(gold), 4),
                # Claims only one of the two gets right, by gold class.
                "by_class": {c: {f"only_{a}": int(sum(c in g for g, x in
                                                      zip(gold, only_a, strict=True) if x)),
                                 f"only_{b}": int(sum(c in g for g, x in
                                                      zip(gold, only_b, strict=True) if x))}
                             for c in present},
            }  # fmt: skip
        for name, p in holm(pvalues).items():
            pairs[name]["macro_f1_p"] = round(float(pvalues[name]), 4)
            pairs[name]["macro_f1_p_holm"] = p

        right = np.stack([s.right for s in scored.values()])
        n_right = Counter(int(x) for x in right.sum(0))
        report[split] = {
            "examples": len(examples),
            "applications": len(set(apps)),
            "resamples": RESAMPLES,
            "variants": variants,
            "pairs": pairs,
            "agreement": {
                "variants_right": {str(k): n_right[k] for k in range(len(scored) + 1)},
                "any_right": round(float(right.any(0).mean()), 4),
                "all_right": round(float(right.all(0).mean()), 4),
            },
        }
    out = Path(args.out)
    if args.key:
        report = (json.loads(out.read_text()) if out.exists() else {}) | {args.key: report}
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
