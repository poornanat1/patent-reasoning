"""DPO records: a preference pair as the prompt and the two completions DPO compares.

The prompt is built exactly as for SFT (``train.sft_records``) and generation: the zero-shot
messages under the chat template, thinking off. Both completions are serialized the way the
model writes, and end with ``eos``, so chosen, rejected and the SFT targets share one format
and the pair differs only in content.

A pair is excluded when the prompt plus the longer completion exceeds ``max_tokens``, the
same limit SFT trained under.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable

from patent_reasoning.model.output import serialize
from patent_reasoning.model.prompt import messages
from patent_reasoning.schema import ExampleInput, ModelOutput


def prompt(inp: ExampleInput, render: Callable[[list[dict[str, str]]], str]) -> str:
    return render(messages(inp))


def completion(output: ModelOutput, eos: str) -> str:
    return serialize(output) + eos


def records(
    pairs: Iterable[dict],
    render: Callable[[list[dict[str, str]]], str],
    count_tokens: Callable[[str], int],
    max_tokens: int,
    eos: str,
) -> tuple[list[dict], Counter]:
    """Prompt/chosen/rejected records from pair dicts (``Pair.to_dict``), and a tally of
    exclusions. ``render`` applies the chat template with a generation prompt."""
    out, excluded = [], Counter()
    for pair in pairs:
        text = prompt(ExampleInput.model_validate(pair["input"]), render)
        chosen = completion(ModelOutput.model_validate(pair["chosen"]), eos)
        rejected = completion(ModelOutput.model_validate(pair["rejected"]), eos)
        longest = max(count_tokens(chosen), count_tokens(rejected))
        if count_tokens(text) + longest > max_tokens:
            excluded["over_max_tokens"] += 1
            continue
        out.append({"pair_id": pair["pair_id"], "type": pair["type"], "prompt": text,
                    "chosen": chosen, "rejected": rejected})  # fmt: skip
    return out, excluded
