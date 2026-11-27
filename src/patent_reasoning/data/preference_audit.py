"""Audit of the DPO preference pairs: the review sample, its sheet, and the tallies.

A pair is only useful if its chosen side is really the better answer. The review gives each
sampled pair one verdict:

- ``clear``: the chosen output is better, for the reason the pair type intends
- ``ambiguous``: a careful reader couldn't say which is better (the rejected output's
  "error" may be right, or the two differ in something the input can't settle)
- ``wrong``: the rejected output is the better one (usually a wrong label)

and one ``cause`` from ``CAUSES`` when the verdict isn't ``clear``.
"""

from __future__ import annotations

import hashlib
import re

from patent_reasoning.data.claim_records import word_coverage
from patent_reasoning.schema import Example

VERDICTS = ("clear", "ambiguous", "wrong")
CAUSES = (
    "",  # clear
    "label_wrong",  # the target's decision is wrong or can't be read off the action
    "equally_supported",  # the rejected citation or mapping supports the limitation as well
    "ground_not_decidable",  # the input can't settle which ground applies
    "chosen_flawed",  # the chosen mapping or explanation is itself wrong or off-claim
    "other",
)
_SPACES = re.compile(r"\s+")


def clip(text: str, n: int) -> str:
    text = _SPACES.sub(" ", text).strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def sample(pairs: list[dict], quotas: dict[str, int], salt: str) -> list[dict]:
    """Up to ``quotas[type]`` pairs of each type, in salted-hash order."""

    def order(pair: dict) -> str:
        return hashlib.sha256(f"{salt}:{pair['pair_id']}".encode()).hexdigest()

    out = []
    for kind, n in quotas.items():
        out += sorted((p for p in pairs if p["type"] == kind), key=order)[:n]
    return out


def changed_mappings(pair: dict) -> list[tuple[dict | None, dict | None]]:
    """(chosen mapping, rejected mapping) for each limitation the two sides map differently."""
    chosen = {m["limitation"]: m for m in pair["chosen"]["claim_mapping"]}
    rejected = {m["limitation"]: m for m in pair["rejected"]["claim_mapping"]}
    limitations = list(chosen) + [lim for lim in rejected if lim not in chosen]
    return [(chosen.get(lim), rejected.get(lim)) for lim in limitations
            if chosen.get(lim) != rejected.get(lim)]  # fmt: skip


def coverage(mapping: dict | None, passages: dict[str, str]) -> float | None:
    """The best share of the limitation's content words any cited passage contains."""
    if not mapping or not mapping["passage_ids"]:
        return None
    texts = [passages[p] for p in mapping["passage_ids"] if p in passages]
    return max((word_coverage(mapping["limitation"], t) for t in texts), default=0.0)


def _decision(output: dict) -> str:
    grounds = [f"{g['statute']} over {', '.join(g['references']) or '-'}"
               for g in output["grounds"]]  # fmt: skip
    return "; ".join(grounds) or "no rejection"


def _mapping(mapping: dict | None, passages: dict[str, str]) -> str:
    if mapping is None:
        return "(not mapped)"
    cov = coverage(mapping, passages)
    head = f"disclosed={mapping['disclosed']} {mapping['document_id'] or '-'}"
    if cov is not None:
        head += f" (coverage {cov:.2f})"
    cited = [f"`{p}`: {clip(passages.get(p, '(NOT IN INPUT)'), 320)}"
             for p in mapping["passage_ids"]]  # fmt: skip
    return head + "".join(f"\n        - {c}" for c in cited)


def render(pair: dict, example: Example, dispositions: list[str], max_mappings: int = 3) -> str:
    """One pair as Markdown for the manual review."""
    inp, chosen, rejected = pair["input"], pair["chosen"], pair["rejected"]
    passages = {p["passage_id"]: p["text"] for d in inp["prior_art"] for p in d["passages"]}
    docs = [f"{d['document_id']} ({len(d['passages'])})" for d in inp["prior_art"]]
    lines = [
        f"## {pair['pair_id']}",
        f"- split `{pair['split']}`, flags: {', '.join(example.provenance.flags) or 'none'}",
        f"- prior art in input: {'; '.join(docs) or 'none'}",
        "",
        f"**Claim {inp['claim']['number']}.** {clip(inp['claim']['text'], 700)}",
    ]
    for parent in inp["parent_claims"][:1]:
        lines.append(f"\n**Parent claim {parent['number']}.** {clip(parent['text'], 350)}")
    lines += ["", "**Office action on this claim.**"]
    found = [f"- {clip(s, 300)}" for s in dispositions[:4]]
    lines += found or ["- (no disposition sentence found)"]
    lines += [
        "",
        f"**Chosen.** {_decision(chosen)} · {chosen['evidence_status']}",
        f"- explanation: {clip(chosen['explanation'] or '(empty)', 600)}",
        f"**Rejected.** {_decision(rejected)} · {rejected['evidence_status']}",
        f"- explanation: {clip(rejected['explanation'] or '(empty)', 600)}",
    ]
    changed = changed_mappings(pair)
    if changed:
        lines += ["", f"**Mappings that differ** ({len(changed)}, first {max_mappings} shown)."]
    for good, bad in changed[:max_mappings]:
        limitation = (good or bad)["limitation"]
        lines.append(f'- "{clip(limitation, 220)}"')
        lines.append(f"    - chosen: {_mapping(good, passages)}")
        lines.append(f"    - rejected: {_mapping(bad, passages)}")
    return "\n".join(lines) + "\n"
