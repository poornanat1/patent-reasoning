"""Optimize a program's instructions with GEPA (dspy.GEPA), on train examples only.

GEPA runs the program on a few examples, shows a reflection model the inputs, the outputs
and the written feedback (patent_reasoning.optim.feedback), and asks it for a better
instruction for one module at a time. A candidate that does better on its minibatch is
scored on a fixed selection set; the best candidate on that set is the result.

Both sets come from the train split, with equal numbers per decision class, one claim per
application, and no application in both. Validation, test and OOD are never read here, so
the optimized prompt is compared on validation on the same terms as every other variant.

The budget is ``max_metric_calls``: the number of times the program is run on an example.

Writes, under ``optimize.out_dir``: GEPA's own log directory (a rerun resumes from it),
``result.json`` (every candidate, its score, the calls and tokens used), and the optimized
instructions as JSON at ``optimize.instructions_out``, which scripts/run_program.py reads.

Usage: python scripts/optimize_gepa.py configs/optim/<variant>.yaml [--max-metric-calls N]
"""

import argparse
import json
import time
from pathlib import Path

import dspy
import mlflow

from patent_reasoning.config import load_config
from patent_reasoning.optim import client, feedback, modules
from patent_reasoning.schema import Example
from patent_reasoning.tracking import start_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--max-metric-calls", type=int, help="overrides the config's budget")
    parser.add_argument("--seed", type=int, help="another search seed: other train examples "
                        "and minibatches. Writes to <out_dir>_seed<N>, <instructions>_seed<N>")
    args = parser.parse_args()
    cfg = load_config(args.config)
    p, o = cfg.params, cfg.params["optimize"]
    seed = cfg.seed if args.seed is None else args.seed
    if args.seed is not None:
        o["out_dir"] += f"_seed{seed}"
        o["instructions_out"] = o["instructions_out"].replace(".json", f"_seed{seed}.json")
    budget = args.max_metric_calls or o["max_metric_calls"]
    out_dir = Path(o["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train = [Example.model_validate_json(line)
             for line in open(Path(p["splits_dir"]) / "train.jsonl")]  # fmt: skip
    reflect_on = feedback.balanced_sample(train, o["train_per_class"], seed)
    select_on = feedback.balanced_sample(
        train, o["select_per_class"], seed + 1,
        exclude_applications={e.provenance.application_id for e in reflect_on},
    )  # fmt: skip
    (out_dir / "examples.json").write_text(json.dumps(
        {"reflect_on": [e.example_id for e in reflect_on],
         "select_on": [e.example_id for e in select_on]}, indent=2) + "\n")  # fmt: skip
    print(f"{len(reflect_on)} examples to reflect on, {len(select_on)} to select on")

    def as_dspy(examples):
        return [dspy.Example(inp=e.input, example=e).with_inputs("inp") for e in examples]

    task = client.from_config(p["model"], seed=seed)
    client.configure(task)
    modules.TRACE_PASSAGE_CHARS = o.get("reflection_passage_chars")
    r = dict(o["reflection"])
    reflection_lm = dspy.LM(r.pop("model"), **r)
    program = modules.build(p["program"], p.get("max_tokens"))
    gepa = dspy.GEPA(
        metric=feedback.metric, max_metric_calls=budget, reflection_lm=reflection_lm,
        reflection_minibatch_size=o["reflection_minibatch_size"],
        num_threads=o["num_threads"], log_dir=str(out_dir / "gepa"), track_stats=True,
        seed=seed,
    )  # fmt: skip

    with start_run(cfg, run_name=f"{cfg.name}-optimize"):
        mlflow.set_tags({"stage": "optimize", "search_seed": str(seed)})
        start = time.perf_counter()
        best = gepa.compile(program, trainset=as_dspy(reflect_on), valset=as_dspy(select_on))
        hours = (time.perf_counter() - start) / 3600
        d = best.detailed_results
        reflection = {"calls": len(reflection_lm.history),
                      "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}  # fmt: skip
        for h in reflection_lm.history:
            usage = h.get("usage") or {}
            reflection["prompt_tokens"] += usage.get("prompt_tokens", 0)
            reflection["completion_tokens"] += usage.get("completion_tokens", 0)
            reflection["cost_usd"] += h.get("cost") or 0.0
        if not reflection["calls"]:
            raise SystemExit("the reflection model was never called, so nothing was optimized: "
                             "see the log for why its calls failed")
        result = {
            "program": p["program"],
            "budget_metric_calls": budget,
            "metric_calls": d.total_metric_calls,
            "full_selection_evals": d.num_full_val_evals,
            "hours": round(hours, 2),
            "seed_score": d.val_aggregate_scores[0],
            "best_score": d.val_aggregate_scores[d.best_idx],
            "best_candidate": d.best_idx,
            "candidate_scores": d.val_aggregate_scores,
            "candidate_parents": d.parents,
            "candidate_found_at_metric_call": d.discovery_eval_counts,
            "task_model": dict(task.usage),
            "reflection_model": reflection,
            "candidates": [modules.get_instructions(c) for c in d.candidates],
        }
        (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        instructions = modules.get_instructions(best)
        Path(o["instructions_out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(o["instructions_out"]).write_text(
            json.dumps(instructions, indent=2, ensure_ascii=False) + "\n")  # fmt: skip
        mlflow.log_metrics({
            "seed_score": result["seed_score"], "best_score": result["best_score"],
            "metric_calls": d.total_metric_calls, "candidates": len(d.candidates),
            "hours": hours, "task_calls": task.usage["calls"],
            "task_prompt_tokens": task.usage["prompt_tokens"],
            "task_completion_tokens": task.usage["completion_tokens"],
            "reflection_calls": reflection["calls"],
            "reflection_prompt_tokens": reflection["prompt_tokens"],
            "reflection_completion_tokens": reflection["completion_tokens"],
            "reflection_cost_usd": reflection["cost_usd"],
        })  # fmt: skip
        mlflow.log_dict(result, "result.json")
        print(json.dumps({k: v for k, v in result.items() if k != "candidates"}, indent=2))


if __name__ == "__main__":
    main()
