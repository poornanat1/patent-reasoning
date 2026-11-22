"""Build DPO preference pairs from the train and validation splits.

For each split:

1. Programmatic pairs for every example with an SFT target (see
   patent_reasoning.data.preferences).
2. Model pairs, when the split has SFT outputs (``model_outputs``): one per example the
   model gets wrong. A missing file is skipped with a warning, so the programmatic pairs
   build without a GPU.
3. Pairs whose prompt plus longer completion exceeds ``max_tokens`` are dropped. Then
   false-allowance pairs are capped at the number of false-rejection pairs
   (``balance_decision_pairs``).
4. Each type is cut to its quota (``quotas``), spread over as many examples as possible.

Writes {split}.jsonl (one pair per line: input, chosen, rejected) to the config's out_dir,
and the summary to the config's report path and MLflow.

Usage: uv run python scripts/build_preferences.py [configs/preferences.yaml]
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import mlflow

from patent_reasoning.config import load_config
from patent_reasoning.data.preferences import (
    MODEL_PAIR_TYPES,
    PAIR_TYPES,
    Pair,
    make_pairs,
    model_pairs,
    select,
)
from patent_reasoning.data.splits import EVAL_SPLITS
from patent_reasoning.schema import Example
from patent_reasoning.tracking import start_run
from patent_reasoning.train.dpo_records import completion, prompt

TYPES = PAIR_TYPES + MODEL_PAIR_TYPES


def balance(pairs: list[Pair]) -> list[Pair]:
    """Keep no more false-allowance pairs (which push toward rejecting) than false-rejection
    pairs (which push toward allowing), so DPO doesn't shift the decision prior."""
    limit = sum(pair.type == "false_rejection" for pair in pairs)
    allowance = sorted(
        (pair for pair in pairs if pair.type == "false_allowance"),
        key=lambda pair: hashlib.sha256(pair.pair_id.encode()).hexdigest(),
    )
    keep = {pair.pair_id for pair in allowance[:limit]}
    return [pair for pair in pairs if pair.type != "false_allowance" or pair.pair_id in keep]


def load_outputs(path: str | None) -> dict[str, list[str]] | None:
    """Example ID -> the model's output texts, from a generations file (``text``) or a
    samples file written with ``--texts``."""
    if not path or not Path(path).exists():
        if path:
            print(f"warning: {path} not found, no model pairs")
        return None
    outputs = {}
    for line in open(path):
        r = json.loads(line)
        outputs[r["example_id"]] = r["texts"] if "texts" in r else [r["text"]]
    return outputs


def length_filter(pairs: list[Pair], max_tokens: int, model: dict) -> tuple[list[Pair], int]:
    """Drop pairs over ``max_tokens``, counted with the model's tokenizer and chat template
    exactly as DPO training will render them."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model["id"], revision=model["revision"])

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    def render(msgs: list[dict[str, str]]) -> str:
        return tok.apply_chat_template(msgs, add_generation_prompt=True,
                                       enable_thinking=False, tokenize=False)  # fmt: skip

    prompt_tokens: dict[str, int] = {}
    kept = []
    for pair in pairs:
        if pair.example_id not in prompt_tokens:
            prompt_tokens[pair.example_id] = count(prompt(pair.example.input, render))
        longest = max(count(completion(o, tok.eos_token)) for o in (pair.chosen, pair.rejected))
        if prompt_tokens[pair.example_id] + longest <= max_tokens:
            kept.append(pair)
    return kept, len(pairs) - len(kept)


def decisions(outputs) -> dict[str, int]:
    return dict(Counter("+".join(sorted(o.decision)) for o in outputs).most_common())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="configs/preferences.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    p = cfg.params
    assert not set(p["splits"]) & (set(EVAL_SPLITS) - {"val"}), "test sets never feed DPO"
    out_dir = Path(p["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    limitations = {
        r["example_id"]: r["limitations"] for r in map(json.loads, open(p["claim_records"]))
    }

    with start_run(cfg):
        summary = {"pair_types": list(TYPES), "quotas": p.get("quotas"), "splits": {}}
        for split in p["splits"]:
            examples = [Example.model_validate_json(line)
                        for line in open(Path(p["splits_dir"]) / f"{split}.jsonl")]  # fmt: skip
            pairs = [pair for e in examples
                     for pair in make_pairs(e, split, limitations[e.example_id])]  # fmt: skip
            outputs = load_outputs(p.get("model_outputs", {}).get(split))
            model = {}
            if outputs is not None:
                found = [e for e in examples if e.example_id in outputs]
                made = [pair for e in found
                        for pair in model_pairs(e, split, outputs[e.example_id])]  # fmt: skip
                model = {"examples_with_outputs": len(found), "outputs": sum(
                    len(outputs[e.example_id]) for e in found), "pairs": len(made)}  # fmt: skip
                pairs += made
            available = Counter(pair.type for pair in pairs)
            pairs, too_long = length_filter(pairs, p["max_tokens"], p["tokenizer"])
            if p["balance_decision_pairs"]:
                pairs = balance(pairs)
            fitting = Counter(pair.type for pair in pairs)
            if quotas := (p.get("quotas") or {}).get(split):
                pairs = select(pairs, quotas)
            with open(out_dir / f"{split}.jsonl", "w") as f:
                f.writelines(json.dumps(pair.to_dict()) + "\n" for pair in pairs)
            by_type = Counter(pair.type for pair in pairs)
            summary["splits"][split] = {
                "examples": len(examples),
                "model_outputs": model or None,
                "available_by_type": {t: available[t] for t in TYPES},
                "over_max_tokens": too_long,
                "fitting_by_type": {t: fitting[t] for t in TYPES},
                "pairs": len(pairs),
                "examples_with_pairs": len({pair.example_id for pair in pairs}),
                "pairs_by_type": {t: by_type[t] for t in TYPES},
                "chosen_decision": decisions(pair.chosen for pair in pairs),
                "rejected_decision": decisions(pair.rejected for pair in pairs),
            }
        Path(p["report"]).write_text(json.dumps(summary, indent=2) + "\n")
        mlflow.log_metrics({f"{s}_pairs": v["pairs"] for s, v in summary["splits"].items()})
        mlflow.log_dict(summary, "summary.json")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
