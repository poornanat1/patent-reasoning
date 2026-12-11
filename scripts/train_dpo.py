"""DPO from the SFT adapter, on the preference pairs.

Loads the base model in 4-bit NF4 with the SFT adapter as a trainable ``PeftModel``. TRL's
DPOTrainer then copies that adapter into a frozen "ref" adapter, so the policy starts at the
SFT model and the reference stays there. Pairs become prompt/chosen/rejected records
(patent_reasoning.train.dpo_records), with the same prompt and completion format as SFT.

Before training it checks, and prints, that:

- the policy adapter is trainable and the reference adapter is frozen and equal to it
- no sequence is longer than ``data.max_tokens``, so nothing is truncated
- the first pair's completions start right after the prompt and end with the end token

Checkpoints go to ``<out_dir>/checkpoint-*`` (resumable with --resume), the final policy
adapter alone to ``<out_dir>/final``, and the pair counts to ``<out_dir>/data_summary.json``.
Runs on CUDA (bitsandbytes), or on CPU without quantization when ``model.quant_type`` is null.

Usage: python scripts/train_dpo.py configs/training/dpo.yaml [--max-steps N] [--resume]
       [--out-dir DIR]   (--max-steps for a smoke test)
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import mlflow

from patent_reasoning.config import load_config
from patent_reasoning.tracking import start_run
from patent_reasoning.train.dpo_records import records


def load_pairs(preferences_dir: str, split: str) -> list[dict]:
    return [json.loads(line) for line in open(Path(preferences_dir) / f"{split}.jsonl")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--resume", action="store_true", help="from the last checkpoint")
    parser.add_argument("--out-dir", help="overrides the config's out_dir")
    args = parser.parse_args()
    cfg = load_config(args.config)
    p = cfg.params
    m, d, dpo, t = p["model"], p["data"], p["dpo"], p["train"]
    out_dir = Path(args.out_dir or p["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"])

    def render(msgs: list[dict[str, str]]) -> str:
        return tokenizer.apply_chat_template(msgs, add_generation_prompt=True,
                                             enable_thinking=False, tokenize=False)  # fmt: skip

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    # An ablation drops pair types from train only, so every run shares the same eval pairs.
    dropped = set(d.get("exclude_train_types") or [])
    built, summary = {}, {}
    for split in ("train", "val"):
        pairs = load_pairs(d["preferences_dir"], split)
        if split == "train":
            assert dropped <= {x["type"] for x in pairs}, "unknown pair type to exclude"
            pairs = [x for x in pairs if x["type"] not in dropped]
        recs, excluded = records(pairs, render, count, d["max_tokens"], eos=tokenizer.eos_token)
        built[split] = recs
        summary[split] = {"pairs": len(recs), "excluded": dict(excluded),
                          "types": dict(Counter(r["type"] for r in recs))}  # fmt: skip
    summary["train"]["excluded_types"] = sorted(dropped)
    summary["val"]["used_for_eval_loss"] = min(d["eval_pairs"], len(built["val"]))
    (out_dir / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if d["require_model_pairs"]:
        assert any(k.startswith("model_") for k in summary["train"]["types"]), (
            "no model-error pairs in train: run scripts/run_dpo_negatives.sh and rebuild the pairs"
        )

    def dataset(recs: list[dict]) -> Dataset:
        return Dataset.from_list([{k: r[k] for k in ("prompt", "chosen", "rejected")}
                                  for r in recs])  # fmt: skip

    train = dataset(built["train"]).shuffle(seed=cfg.seed)
    val = dataset(built["val"][: d["eval_pairs"]])

    quantization = m["quant_type"] and BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type=m["quant_type"],
        bnb_4bit_use_double_quant=m["double_quant"],
        bnb_4bit_compute_dtype=getattr(torch, m["compute_dtype"]),
    )  # fmt: skip
    base = AutoModelForCausalLM.from_pretrained(
        m["id"], revision=m["revision"], dtype=getattr(torch, m["compute_dtype"]),
        attn_implementation="sdpa", quantization_config=quantization or None,
    )  # fmt: skip
    model = PeftModel.from_pretrained(base, m["adapter"], is_trainable=True)

    config = DPOConfig(
        output_dir=str(out_dir), seed=cfg.seed, num_train_epochs=t["epochs"],
        max_steps=args.max_steps, learning_rate=t["learning_rate"],
        lr_scheduler_type=t["lr_scheduler"], warmup_steps=t["warmup_ratio"],  # a ratio below 1
        per_device_train_batch_size=t["per_device_batch_size"],
        per_device_eval_batch_size=t["per_device_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        gradient_checkpointing=t["gradient_checkpointing"],
        bf16=m["compute_dtype"] == "bfloat16" and torch.cuda.is_available(),
        max_length=d["max_tokens"], beta=dpo["beta"], loss_type=[dpo["loss_type"]],
        ld_alpha=dpo["ld_alpha"], precompute_ref_log_probs=dpo["precompute_ref_log_probs"],
        precompute_ref_batch_size=dpo.get("precompute_ref_batch_size"),
        logging_steps=t["logging_steps"], eval_strategy="steps", eval_steps=t["eval_steps"],
        save_steps=t["save_steps"], save_total_limit=t["save_total_limit"],
        report_to=["mlflow"], dataset_num_proc=8,
    )  # fmt: skip
    trainer = DPOTrainer(model=model, args=config, train_dataset=train, eval_dataset=val,
                         processing_class=tokenizer)  # fmt: skip

    # The policy ("default") trains; the reference ("ref") is frozen and starts equal to it.
    policy = trainer.accelerator.unwrap_model(trainer.model)
    assert set(policy.peft_config) == {"default", "ref"}, sorted(policy.peft_config)
    params = dict(policy.named_parameters())
    trainable = [n for n, x in params.items() if x.requires_grad]
    assert trainable and all(".default." in n for n in trainable), "only the policy adapter trains"
    for name in trainable:
        assert torch.equal(params[name], params[name.replace(".default.", ".ref.")]), name
    # Nothing is truncated, and the completions are what the loss covers.
    tokenized = [x for split in (trainer.train_dataset, trainer.eval_dataset) for x in split]
    longest = max(len(x["prompt_ids"]) + max(len(x["chosen_ids"]), len(x["rejected_ids"]))
                  for x in tokenized)  # fmt: skip
    assert longest <= d["max_tokens"], f"a sequence of {longest} tokens would be truncated"
    assert len(trainer.train_dataset) == len(train), "a pair's prompt alone fills the limit"
    first = trainer.train_dataset[0]
    check = {"policy_tensors": len(trainable),
             "policy_parameters": sum(params[n].numel() for n in trainable),
             "longest_sequence": longest,
             "prompt_end": tokenizer.decode(first["prompt_ids"][-12:]),
             "chosen_start": tokenizer.decode(first["chosen_ids"][:24]),
             "chosen_end": tokenizer.decode(first["chosen_ids"][-8:]),
             "rejected_end": tokenizer.decode(first["rejected_ids"][-8:])}  # fmt: skip
    print(json.dumps(check, indent=2), flush=True)
    for side in ("chosen", "rejected"):
        text = tokenizer.decode(first[f"{side}_ids"])
        assert text.startswith("{") and text.rstrip().endswith(tokenizer.eos_token), side

    resume = None
    if args.resume:
        checkpoints = sorted(out_dir.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[1]))
        assert checkpoints, f"no checkpoint in {out_dir} to resume from"
        resume = str(checkpoints[-1])
        # A checkpoint holds the policy adapter at its root and the reference in ref/. When a
        # checkpoint has adapters in subfolders, transformers reloads only those, so the policy
        # would restart from the SFT weights. Load it here.
        policy.load_adapter(resume, "default", is_trainable=True)
        moved = sum(not torch.equal(params[n], params[n.replace(".default.", ".ref.")])
                    for n in trainable)  # fmt: skip
        assert moved, f"the policy in {resume} equals the reference"
        assert [n for n, x in policy.named_parameters() if x.requires_grad] == trainable
        print(f"resuming from {resume}: {moved} of {len(trainable)} policy tensors differ "
              "from the reference", flush=True)  # fmt: skip

    with start_run(cfg, run_name=f"{cfg.name}-train"):
        mlflow.set_tags({"stage": "train", "max_steps": str(args.max_steps)})
        mlflow.log_dict(summary, "data_summary.json")
        mlflow.log_dict(check, "setup_check.json")
        trainer.train(resume_from_checkpoint=resume)
        if resume:  # the reload inside train() must not have reset the policy
            assert any(not torch.equal(params[n], params[n.replace(".default.", ".ref.")])
                       for n in trainable), "the policy was reset on resume"  # fmt: skip
        policy.save_pretrained(str(out_dir / "final"), selected_adapters=["default"])
        tokenizer.save_pretrained(str(out_dir / "final"))


if __name__ == "__main__":
    main()
