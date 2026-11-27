import json
from pathlib import Path

from patent_reasoning.data.preference_audit import changed_mappings, coverage, render, sample
from patent_reasoning.data.preferences import make_pairs
from patent_reasoning.schema import Example

REJECTED = Example.model_validate(
    json.loads(Path("docs/schemas/examples/rejection_102.json").read_text())
)
PAIRS = [p.to_dict() for p in make_pairs(REJECTED, "train", REJECTED.input.limitations)]


def test_sample_takes_each_types_quota_in_a_fixed_order():
    pairs = [p | {"pair_id": f"{i}:{p['type']}"} for i in range(5) for p in PAIRS]
    drawn = sample(pairs, {"false_allowance": 2, "unsupported_rejection": 9}, "salt")
    assert [p["type"] for p in drawn] == ["false_allowance"] * 2 + ["unsupported_rejection"] * 5
    assert drawn == sample(pairs, {"false_allowance": 2, "unsupported_rejection": 9}, "salt")
    assert drawn[:2] != sample(pairs, {"false_allowance": 2}, "other salt")


def test_changed_mappings_and_coverage():
    pair = next(p for p in PAIRS if p["type"] == "unsupported_rejection")
    [(good, bad)] = changed_mappings(pair)
    assert good["passage_ids"] and not bad["passage_ids"]
    passages = {p.passage_id: p.text for d in REJECTED.input.prior_art for p in d.passages}
    assert coverage(good, passages) > 0 and coverage(bad, passages) is None


def test_render_shows_both_sides_and_the_office_action():
    pair = next(p for p in PAIRS if p["type"] == "false_allowance")
    text = render(pair, REJECTED, ["Claims 1-3 are rejected under 35 U.S.C. 102."])
    assert "**Chosen.** 102 over" in text and "**Rejected.** no rejection" in text
    assert "Claims 1-3 are rejected" in text and "Mappings that differ" in text
