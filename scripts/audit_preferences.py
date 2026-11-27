"""Audit the DPO preference pairs.

Two stages:

- ``sheet``: draws the review sample (per split and pair type) from the built pairs and
  writes it as Markdown batches, each pair with the office action sentences that dispose of
  its claim, to the config's sheet_dir.
- ``summarize``: validates the manual verdicts (one JSON object per line: ``pair_id``,
  ``verdict``, ``cause``, ``notes``) and writes the tallies per pair type to the config's
  report path and MLflow. Each reviewed pair is also traced into the current build: kept or
  dropped or rebuilt, so the summary shows what the filters added after the review removed.

Usage: uv run python scripts/audit_preferences.py {sheet,summarize} [configs/preference_audit.yaml]
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import mlflow

from patent_reasoning.config import load_config
from patent_reasoning.data.dataset_audit import disposition_sentences, wilson
from patent_reasoning.data.joined import xml_download_url
from patent_reasoning.data.odp import ODPClient
from patent_reasoning.data.office_action import parse_blocks
from patent_reasoning.data.preference_audit import CAUSES, VERDICTS, render, sample
from patent_reasoning.schema import Example
from patent_reasoning.tracking import start_run


def load_pairs(p: dict, split: str) -> list[dict]:
    return [json.loads(line) for line in open(Path(p["preferences_dir"]) / f"{split}.jsonl")]


def digest(pair: dict) -> str:
    """Fingerprint of a pair's two outputs, so a rebuilt pair with the same ID but different
    content counts as a different pair."""
    sides = json.dumps([pair["chosen"], pair["rejected"]], sort_keys=True)
    return hashlib.sha256(sides.encode()).hexdigest()[:16]


def sheet(p: dict) -> None:
    drawn = [pair for split, quotas in p["quotas"].items()
             for pair in sample(load_pairs(p, split), quotas, p["salt"])]  # fmt: skip
    wanted = {pair["example_id"] for pair in drawn}
    examples = {}
    for split in p["quotas"]:
        for line in open(Path(p["splits_dir"]) / f"{split}.jsonl"):
            e = Example.model_validate_json(line)
            if e.example_id in wanted:
                examples[e.example_id] = e
    client = ODPClient(p["cache_dir"])
    blocks = {}

    def dispositions(e: Example) -> list[str]:
        ifw = e.provenance.office_action_id
        if ifw not in blocks:
            docs = client.documents(e.provenance.application_id)
            doc = next((d for d in docs if d.get("documentIdentifier") == ifw), None)
            url = xml_download_url(doc)
            xml = client.document_xml(url) if url else None
            blocks[ifw] = parse_blocks(xml) if xml else []
        return disposition_sentences(blocks[ifw], e.input.claim.number)

    out = Path(p["sheet_dir"])
    out.mkdir(parents=True, exist_ok=True)
    n = p["batches"]
    for i in range(n):
        part = drawn[i::n]
        text = [f"# Preference audit batch {i + 1} of {n} ({len(part)} pairs)\n"]
        for pair in part:
            e = examples[pair["example_id"]]
            text.append(render(pair, e, dispositions(e)))
        (out / f"batch-{i + 1}.md").write_text("\n".join(text))
    Path(p["sample"]).write_text(json.dumps(
        [{"pair_id": pair["pair_id"], "split": pair["split"], "type": pair["type"],
          "sha256": digest(pair)} for pair in drawn], indent=1) + "\n")  # fmt: skip
    print(json.dumps(dict(Counter(pair["type"] for pair in drawn)), indent=2))


def summarize(p: dict) -> None:
    drawn = json.load(open(p["sample"]))
    type_of = {x["pair_id"]: x["type"] for x in drawn}
    verdicts = [json.loads(line) for line in open(p["verdicts"]) if line.strip()]
    seen = [v["pair_id"] for v in verdicts]
    assert set(seen) == set(type_of), f"verdicts don't match the sample: {set(seen) ^ set(type_of)}"
    assert len(seen) == len(set(seen)), "duplicate verdicts"
    for v in verdicts:
        assert v["verdict"] in VERDICTS and v["cause"] in CAUSES, v
        assert (v["verdict"] == "clear") == (v["cause"] == ""), f"{v['pair_id']}: cause"
    built = {pair["pair_id"]: digest(pair) for split in p["quotas"]
             for pair in load_pairs(p, split)}  # fmt: skip
    current = {x["pair_id"] for x in drawn if built.get(x["pair_id"]) == x["sha256"]}

    def tally(vs: list[dict]) -> dict:
        bad = [v for v in vs if v["verdict"] != "clear"]
        lo, hi = wilson(len(bad), len(vs))
        still = [v for v in vs if v["pair_id"] in current]
        return {
            "reviewed": len(vs),
            "verdicts": dict(Counter(v["verdict"] for v in vs)),
            "causes": dict(Counter(v["cause"] for v in bad)),
            "not_clear_rate": round(len(bad) / len(vs), 3),
            "not_clear_ci95": [round(lo, 3), round(hi, 3)],
            "in_current_build": len(still),
            "not_clear_in_current_build": sum(v["verdict"] != "clear" for v in still),
        }

    types = list(dict.fromkeys(type_of.values()))
    summary = {
        "rubric": {"verdict": list(VERDICTS), "cause": list(CAUSES)},
        "by_type": {t: tally([v for v in verdicts if type_of[v["pair_id"]] == t]) for t in types},
        "all": tally(verdicts),
    }
    Path(p["report"]).write_text(json.dumps(summary, indent=2) + "\n")
    mlflow.log_metric("not_clear_rate", summary["all"]["not_clear_rate"])
    mlflow.log_dict(summary, "summary.json")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sheet", "summarize"])
    parser.add_argument("config", nargs="?", default="configs/preference_audit.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    with start_run(cfg):
        {"sheet": sheet, "summarize": summarize}[args.stage](cfg.params)


if __name__ == "__main__":
    main()
