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


def _with_passage(example, passage_id, text):
    """The example with one more passage in its first prior-art document."""
    doc = example.input.prior_art[0]
    extra = doc.passages[0].model_copy(update={"passage_id": passage_id, "text": text})
    doc = doc.model_copy(update={"passages": [*doc.passages, extra]})
    inp = example.input.model_copy(update={"prior_art": [doc, *example.input.prior_art[1:]]})
    return example.model_copy(update={"input": inp})


def test_rejection_pairs():
    lims = [m.limitation for m in REJECTED.target.claim_mapping]
    example = _with_passage(REJECTED, "20130173955:0001", "1. Technical Field")
    pairs = _pairs(example, lims)
    assert set(pairs) == {"citation_corruption", "unsupported_rejection", "false_allowance"}
    corrupt = pairs["citation_corruption"].rejected
    assert corrupt.claim_mapping[0].passage_ids == ["20130173955:0001"]  # holds none of its words
    assert corrupt.decision == REJECTED.target.decision
    assert all(not m.passage_ids for m in pairs["unsupported_rejection"].rejected.claim_mapping)
    assert pairs["false_allowance"].rejected.decision == {"no_rejection"}


def test_no_citation_corruption_when_the_other_passages_also_fit_the_limitation():
    lims = [m.limitation for m in REJECTED.target.claim_mapping]
    assert "citation_corruption" not in _pairs(REJECTED, lims)  # [0092] shares its words


def test_false_rejection_of_an_allowable_claim():
    lims = ["the rebuild process is suspended while the enclosure is unavailable"]
    pair = _pairs(ALLOWABLE, lims)["false_rejection"]
    assert pair.example.target.decision == {"no_rejection"}
    assert pair.rejected.decision == {"102"}
    assert pair.rejected.evidence_status == "supported"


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
    lims = ["logging each delayed rebuild", *REJECTED.input.limitations]
    inp = REJECTED.input.model_copy(update={"limitations": lims})
    partial = _with_target(REJECTED.model_copy(update={"input": inp}),
                           evidence_status="partially_supported")  # fmt: skip
    [pair] = make_pairs(partial, "train", lims)
    assert pair.type == "overconfident_support"
    # Both sides map every input limitation in order, as the grammar requires.
    assert [m.limitation for m in pair.chosen.claim_mapping] == lims
    unmapped = pair.chosen.claim_mapping[0]
    assert not unmapped.disclosed and not unmapped.passage_ids
    assert pair.chosen.evidence_status == "partially_supported"
    assert pair.rejected == pair.chosen.model_copy(update={"evidence_status": "supported"})
    assert model_pairs(partial, "train", [serialize(REJECTED.target)]) == []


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


def test_an_alternative_ground_the_model_left_out_is_not_an_error():
    t = REJECTED.target
    both = t.model_copy(update={"grounds": [*t.grounds, _ground(t, "103").grounds[0]]})
    hedged = REJECTED.model_copy(update={"target": both})
    assert model_pairs(hedged, "train", [serialize(t), serialize(_ground(t, "103"))]) == []
    allowed = serialize(t.model_copy(update={"grounds": [], "claim_mapping": [],
                                             "evidence_status": "not_applicable"}))  # fmt: skip
    assert model_pairs(hedged, "train", [allowed])[0].type == "model_false_allowance"


def test_select_keeps_quotas_and_spreads_over_examples():
    examples = [REJECTED.model_copy(update={"example_id": f"x:{i}"}) for i in range(4)]
    lims = REJECTED.input.limitations
    pairs = [p for e in examples for p in make_pairs(e, "train", lims)]
    kept = select(pairs, {"false_allowance": 2, "unsupported_rejection": 2})
    assert sorted(p.type for p in kept) == ["false_allowance"] * 2 + ["unsupported_rejection"] * 2
    assert len({p.example_id for p in kept}) == 4  # no example used twice while others are free
    assert select(pairs, {"false_allowance": 9}) == select(pairs, {"false_allowance": 9})
    assert len(select(pairs, {"false_allowance": 9})) == 4  # short of quota: keep all


def test_dpo_records_share_the_prompt_and_drop_long_pairs():
    pairs = [p.to_dict() for p in make_pairs(REJECTED, "train", REJECTED.input.limitations)]
    recs, excluded = records(pairs, lambda msgs: msgs[-1]["content"], len, 10**6, "<eos>")
    assert len(recs) == len(pairs) and not excluded
    assert all(r["chosen"].endswith("<eos>") and r["rejected"].endswith("<eos>") for r in recs)
    assert all(r["chosen"] == serialize(REJECTED.target) + "<eos>" for r in recs)
    assert len({r["prompt"] for r in recs}) == 1
    recs, excluded = records(pairs, lambda msgs: msgs[-1]["content"], len, 10, "<eos>")
    assert not recs and excluded["over_max_tokens"] == len(pairs)
