import json
from pathlib import Path

from patent_reasoning.data.preferences import (
    grounded_in_input,
    make_pairs,
    model_pairs,
    select,
)
from patent_reasoning.model.output import serialize
from patent_reasoning.schema import Example, Ground
from patent_reasoning.train.dpo_records import records


def _example(name):
    return Example.model_validate(json.loads(Path(f"docs/schemas/examples/{name}").read_text()))


REJECTED = _example("rejection_102.json")  # claim 2, 102 over Hallak, mapped to [0131]
ALLOWABLE = _example("allowable_dependent.json")


def _pairs(example, limitations):
    return {p.type: p for p in make_pairs(example, "train", limitations)}


def test_rejection_pairs():
    lims = [m.limitation for m in REJECTED.target.claim_mapping]
    pairs = _pairs(REJECTED, lims)
    assert set(pairs) == {"citation_corruption", "unsupported_rejection", "false_allowance"}
    corrupt = pairs["citation_corruption"].rejected
    assert corrupt.claim_mapping[0].passage_ids == ["20130173955:0092"]  # visible, not cited
    assert corrupt.decision == REJECTED.target.decision
    assert all(not m.passage_ids for m in pairs["unsupported_rejection"].rejected.claim_mapping)
    assert pairs["false_allowance"].rejected.decision == {"no_rejection"}


def test_false_rejection_of_an_allowable_claim():
    lims = ["the rebuild process is suspended while the enclosure is unavailable"]
    pair = _pairs(ALLOWABLE, lims)["false_rejection"]
    assert pair.example.target.decision == {"no_rejection"}
    assert pair.rejected.decision == {"102"}
    assert pair.rejected.evidence_status == "supported"


def test_overconfident_support_invents_the_missing_mappings():
    partial = REJECTED.target.model_copy(update={"evidence_status": "partially_supported"})
    example = REJECTED.model_copy(update={"target": partial})
    lims = [REJECTED.target.claim_mapping[0].limitation, "logging each delayed rebuild"]
    rejected = _pairs(example, lims)["overconfident_support"].rejected
    assert rejected.evidence_status == "supported"
    assert [m.limitation for m in rejected.claim_mapping] == lims


def test_every_rejected_output_stays_inside_the_input():
    for example, lims in [(REJECTED, ["inhibiting a rebuild"]), (ALLOWABLE, ["a spare disk"])]:
        for pair in make_pairs(example, "train", lims):
            assert grounded_in_input(example, pair.rejected)
            assert pair.rejected != example.target


def _with_target(example, **update):
    return example.model_copy(update={"target": example.target.model_copy(update=update)})


def test_a_rejection_with_no_mapped_limitation_gives_no_pairs():
    empty = _with_target(REJECTED, claim_mapping=[], evidence_status="partially_supported")
    assert make_pairs(empty, "train", ["inhibiting a rebuild"]) == []
    assert model_pairs(empty, "train", [serialize(REJECTED.target)]) == []


def test_a_partly_mapped_rejection_is_only_the_chosen_side_of_overconfident_support():
    lims = REJECTED.input.limitations + ["logging each delayed rebuild"]
    inp = REJECTED.input.model_copy(update={"limitations": lims})
    partial = _with_target(REJECTED.model_copy(update={"input": inp}),
                           evidence_status="partially_supported")  # fmt: skip
    pairs = make_pairs(partial, "train", lims)
    assert [p.type for p in pairs] == ["overconfident_support"]
    assert pairs[0].chosen.evidence_status == "partially_supported"


def test_chosen_is_the_sft_target():
    pair = _pairs(ALLOWABLE, ["a spare disk"])["false_rejection"]
    assert pair.chosen.explanation == ""  # SFT's empty explanation, not None
    assert pair.to_dict()["chosen"]["explanation"] == ""


def _ground(output, statute):
    return output.model_copy(update={"grounds": [Ground(statute=statute,
                                                        references=["20130173955"])]})  # fmt: skip


def test_model_pairs_take_the_models_wrong_output():
    t = REJECTED.target
    obvious = serialize(_ground(t, "103"))
    [pair] = model_pairs(REJECTED, "train", [serialize(t), obvious])
    assert pair.type == "model_wrong_ground"
    assert pair.rejected.decision == {"103"} and pair.chosen == t
    allowed = serialize(t.model_copy(update={"grounds": [], "claim_mapping": [],
                                             "evidence_status": "not_applicable"}))  # fmt: skip
    assert model_pairs(REJECTED, "train", [allowed])[0].type == "model_false_allowance"
    assert model_pairs(REJECTED, "train", [serialize(t), "not json"]) == []


def test_a_wrong_decision_outranks_a_citation_outside_the_input():
    t = REJECTED.target
    m = t.claim_mapping[0].model_copy(update={"passage_ids": ["20130173955:0999"]})
    outside = serialize(t.model_copy(update={"claim_mapping": [m]}))
    assert model_pairs(REJECTED, "train", [outside])[0].type == "model_outside_input"
    [pair] = model_pairs(REJECTED, "train", [outside, serialize(_ground(t, "103"))])
    assert pair.type == "model_wrong_ground"


def test_select_keeps_quotas_and_spreads_over_examples():
    examples = [REJECTED.model_copy(update={"example_id": f"x:{i}"}) for i in range(4)]
    lims = REJECTED.input.limitations
    pairs = [p for e in examples for p in make_pairs(e, "train", lims)]
    kept = select(pairs, {"citation_corruption": 2, "unsupported_rejection": 2})
    assert (
        sorted(p.type for p in kept) == ["citation_corruption"] * 2 + ["unsupported_rejection"] * 2
    )
    assert len({p.example_id for p in kept}) == 4  # no example used twice while others are free
    assert select(pairs, {"citation_corruption": 9}) == select(pairs, {"citation_corruption": 9})
    assert len(select(pairs, {"citation_corruption": 9})) == 4  # short of quota: keep all


def test_dpo_records_share_the_prompt_and_drop_long_pairs():
    pairs = [p.to_dict() for p in make_pairs(REJECTED, "train", REJECTED.input.limitations)]
    recs, excluded = records(pairs, lambda msgs: msgs[-1]["content"], len, 10**6, "<eos>")
    assert len(recs) == len(pairs) and not excluded
    assert all(r["chosen"].endswith("<eos>") and r["rejected"].endswith("<eos>") for r in recs)
    assert all(r["chosen"] == serialize(REJECTED.target) + "<eos>" for r in recs)
    assert len({r["prompt"] for r in recs}) == 1
    recs, excluded = records(pairs, lambda msgs: msgs[-1]["content"], len, 10, "<eos>")
    assert not recs and excluded["over_max_tokens"] == len(pairs)
