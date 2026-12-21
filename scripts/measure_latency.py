"""Measure what a variant costs to run through the vLLM server: latency and throughput.

For each generation config (one that scripts/run_program.py runs, or a one-call config with
``shots``, the few-shot demonstrations), on the first claims of validation and with the
completion cache off:

- **latency**: the claims one at a time, so each time is what a single user waits;
- **throughput**: the claims ``--threads`` at a time, as a batch job would send them.

All variants are measured in the same session on the same server, so the numbers compare.
Nothing is scored here.

Usage: python scripts/measure_latency.py configs/generation/<a>.yaml [<b>.yaml ...]
           --out docs/results/latency.json [--claims 50] [--batch-claims 320] [--threads 64]
"""

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from patent_reasoning.config import load_config
from patent_reasoning.optim import client, modules
from patent_reasoning.schema import Example


def summary(preds, wall: float) -> dict:
    seconds = sorted(p.seconds for p in preds)
    return {
        "claims": len(preds),
        "wall_seconds": round(wall, 1),
        "claims_per_minute": round(60 * len(preds) / wall, 1),
        "seconds_p50": round(statistics.median(seconds), 2),
        "seconds_p95": round(seconds[int(0.95 * (len(seconds) - 1))], 2),
        "calls_per_claim": round(sum(p.calls for p in preds) / len(preds), 2),
        "prompt_tokens_per_claim": round(sum(p.prompt_tokens for p in preds) / len(preds)),
        "completion_tokens_per_claim": round(sum(p.completion_tokens for p in preds) / len(preds)),
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--claims", type=int, default=50, help="claims sent one at a time")
    parser.add_argument("--batch-claims", type=int, default=320, help="claims sent in parallel")
    parser.add_argument("--threads", type=int, default=64)
    args = parser.parse_args()

    out = Path(args.out)
    results = json.loads(out.read_text()) if out.exists() else {}
    for path in args.configs:
        cfg = load_config(path)
        p = cfg.params
        if cfg.name in results:
            continue
        examples = [Example.model_validate_json(line)
                    for line in open(Path(p["splits_dir"]) / "val.jsonl")]  # fmt: skip
        text = Path(p["instructions"]).read_text() if p["instructions"] else None
        program = modules.build(p["program"], p.get("max_tokens"), text and json.loads(text))
        if ids := p.get("shots"):  # the few-shot variant: demonstrations from train
            train = (Example.model_validate_json(line)
                     for line in open(Path(p["splits_dir"]) / "train.jsonl"))  # fmt: skip
            by_id = {e.example_id: e for e in train if e.example_id in ids}
            program = modules.SingleCall(
                p.get("max_tokens"), [(by_id[i].input, by_id[i].target) for i in ids])
        # No cache file, so every request reaches the server.
        client.configure(client.from_config(p["model"] | {"cache_path": None}, seed=cfg.seed))

        # The batch uses claims the one-at-a-time pass has not sent, so the server's prefix
        # cache gives it nothing a cold batch would not have.
        one, batch = examples[:args.claims], examples[args.claims:args.claims + args.batch_claims]
        start = time.perf_counter()
        preds = [program(inp=e.input) for e in one]
        latency = summary(preds, time.perf_counter() - start)
        start = time.perf_counter()
        with ThreadPoolExecutor(args.threads) as pool:
            preds = list(pool.map(lambda e, program=program: program(inp=e.input), batch))
        throughput = summary(preds, time.perf_counter() - start)

        results[cfg.name] = {"served_name": p["model"]["served_name"], "program": p["program"],
                             "one_at_a_time": latency,
                             f"{args.threads}_at_a_time": throughput}  # fmt: skip
        out.write_text(json.dumps(results, indent=2) + "\n")
        print(cfg.name, json.dumps(results[cfg.name]), flush=True)


if __name__ == "__main__":
    main()
