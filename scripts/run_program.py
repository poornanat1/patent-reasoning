"""Generate one split's outputs with a DSPy program (patent_reasoning.optim.modules).

The counterpart of scripts/generate.py for the prompt-optimized variants: the same output
file (``<out_dir>/<split>.jsonl``, one JSON line per example), so scripts/score.py scores it
unchanged. Each row also has ``calls``, the model calls the program made for that example;
tokens and seconds are summed over them.

``program`` is ``modular`` (ClaimParser, EvidenceMapper, RejectionAnalyzer) or ``single``
(one call). ``instructions`` is a JSON file of optimized instructions written by
scripts/optimize_gepa.py, or null for the seed instructions. The task model is a running
vLLM server (scripts/run_gepa.sh starts one), queried from ``threads`` threads. A rerun
skips examples already written.

Two options run a variant of the config without a config of its own, and write to
``<out_dir>_<name>``:

- ``--evidence <condition>`` reads the split from ``data/interim/evidence_ablation/<condition>``
  (scripts/build_evidence_ablation.py);
- ``--instructions <file> --as <name>`` uses another instructions file.

Usage: python scripts/run_program.py configs/generation/<variant>.yaml [--split val] [--limit N]
           [--evidence <condition>] [--instructions <file> --as <name>]
"""

import argparse
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlflow

from patent_reasoning.config import load_config
from patent_reasoning.model.output import parse
from patent_reasoning.optim import client, modules
from patent_reasoning.schema import Example
from patent_reasoning.tracking import start_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--split", help="overrides the config's split")
    parser.add_argument("--limit", type=int, help="first N examples only (in file order)")
    parser.add_argument("--evidence", help="an evidence ablation condition")
    parser.add_argument("--instructions", help="overrides the config's instructions file")
    parser.add_argument("--as", dest="name", help="output suffix for --instructions")
    args = parser.parse_args()
    cfg = load_config(args.config)
    p = cfg.params
    if args.evidence:
        p["splits_dir"] = f"data/interim/evidence_ablation/{args.evidence}"
        p["out_dir"] += f"_{args.evidence}"
    if args.instructions:
        assert args.name, "--instructions needs --as"
        p["instructions"] = args.instructions
        p["out_dir"] += f"_{args.name}"
    split = args.split or p["split"]
    limit = args.limit if args.limit is not None else p.get("limit")
    out = Path(p["out_dir"]) / f"{split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    examples = [Example.model_validate_json(line)
                for line in open(Path(p["splits_dir"]) / f"{split}.jsonl")]  # fmt: skip
    examples = examples[:limit] if limit else examples
    done = {json.loads(line)["example_id"] for line in open(out)} if out.exists() else set()
    todo = [e for e in examples if e.example_id not in done]
    print(f"{split}: {len(examples)} examples, {len(done)} already generated")

    instructions = json.loads(Path(p["instructions"]).read_text()) if p["instructions"] else None
    program = modules.build(p["program"], p.get("max_tokens"), instructions)
    client.configure(client.from_config(p["model"], seed=cfg.seed))

    def run(e: Example) -> dict:
        pred = program(inp=e.input)
        return {"example_id": e.example_id, "text": pred.text, "error": parse(pred.text).error,
                "prompt_tokens": pred.prompt_tokens, "completion_tokens": pred.completion_tokens,
                "seconds": round(pred.seconds, 2), "finish_reason": pred.finish_reason,
                "calls": pred.calls}  # fmt: skip

    with start_run(cfg, run_name=f"{cfg.name}-{split}"), open(out, "a") as f:
        mlflow.set_tags({"run_split": split, "run_limit": str(limit)})
        mlflow.log_dict(modules.get_instructions(program), "instructions.json")
        with ThreadPoolExecutor(p.get("threads", 64)) as pool:
            for i, row in enumerate(pool.map(run, todo), 1):
                f.write(json.dumps(row) + "\n")
                if i % 100 == 0 or i == len(todo):
                    f.flush()
                    print(f"{i}/{len(todo)} generated", flush=True)

        ids = {e.example_id for e in examples}
        rows = [r for r in map(json.loads, open(out)) if r["example_id"] in ids]
        metrics = {
            "examples": len(rows),
            "valid_rate": sum(r["error"] is None for r in rows) / len(rows),
            "truncated_rate": sum(r["finish_reason"] == "length" for r in rows) / len(rows),
            "calls_per_example": sum(r["calls"] for r in rows) / len(rows),
            "seconds_p50": statistics.median(r["seconds"] for r in rows),
            "seconds_total": sum(r["seconds"] for r in rows),
            "prompt_tokens_total": sum(r["prompt_tokens"] for r in rows),
            "completion_tokens_total": sum(r["completion_tokens"] for r in rows),
        }
        mlflow.log_metrics(metrics)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
