import json
from pathlib import Path

import pytest

from patent_reasoning.model.output import generation_schema, parse
from patent_reasoning.model.prompt import SYSTEM, render_input
from patent_reasoning.schema import Example

dspy = pytest.importorskip("dspy")

from patent_reasoning.optim import client, feedback, modules  # noqa: E402

DOC, PASSAGE = "20130173955", "20130173955:0131"


def _example(name: str = "rejection_102") -> Example:
    return Example.model_validate_json(Path(f"docs/schemas/examples/{name}.json").read_text())


class Scripted(client.Client):
    """Answers each stage from a fixed script, and keeps the requests it was sent."""

    def __init__(self, grounds, disclosed=True, cut_off=None, **kwargs):
        super().__init__(**kwargs)
        self.grounds, self.disclosed, self.cut_off = grounds, disclosed, cut_off
        self.requests = []

    def _complete(self, messages, schema, max_tokens):
        self.requests.append((messages, schema, max_tokens))
        fields = set(schema.get("properties") or schema["anyOf"][-1]["properties"])
        art = any(g["statute"] in ("102", "103") for g in self.grounds)
        status = "supported" if art else "not_applicable"
        mapping = [{"limitation": lim, "disclosed": self.disclosed,
                    "document_id": DOC if self.disclosed else None,
                    "passage_ids": [PASSAGE] if self.disclosed else []}
                   for lim in _example().input.limitations]  # fmt: skip
        decision = {"explanation": "because", "grounds": self.grounds, "evidence_status": status}
        if "indefinite" in fields:
            stage, out = "parser", {"indefinite_analysis": "all terms have basis",
                                    "indefinite": False, "ineligible_analysis": "a machine",
                                    "ineligible": False}  # fmt: skip
        elif fields == {"claim_mapping"}:
            stage, out = "mapper", {"claim_mapping": mapping}
        elif "claim_mapping" in fields:
            stage, out = "single", {"claim_mapping": mapping if art else [], **decision}
        else:
            stage, out = "analyzer", decision
        text = json.dumps(out, separators=(",", ":"))
        if stage == self.cut_off:
            return client.Completion(text[:20], 10, 5, 0.5, "length")
        return client.Completion(text, 10, 5, 0.5, "stop")


@pytest.fixture
def scripted():
    def make(*args, **kwargs):
        c = Scripted(*args, **kwargs)
        client.configure(c)
        return c

    yield make
    client.configure(None)


R102 = [{"statute": "102", "references": [DOC]}]
R112 = [{"statute": "112", "references": []}]


def test_stage_schemas_are_the_parts_of_the_generation_schema():
    lims = ["a first thing", "a second thing"]
    full = generation_schema(lims)["anyOf"]
    mapper = modules.mapper_schema(lims)["properties"]["claim_mapping"]
    assert mapper["minItems"] == 2
    assert [e["properties"]["limitation"]["const"] for e in mapper["prefixItems"]] == lims
    assert modules.mapper_schema([])["properties"]["claim_mapping"]["maxItems"] == 0
    analyzer = modules.analyzer_schema(lims)["anyOf"]
    assert len(analyzer) == len(full)
    for part, whole in zip(analyzer, full, strict=True):
        assert list(part["properties"]) == ["explanation", "grounds", "evidence_status"]
        assert part["properties"]["grounds"] == whole["properties"]["grounds"]


def test_pipeline_runs_three_stages_and_assembles_a_valid_output(scripted):
    c = scripted(R102)
    e = _example()
    pred = modules.build("modular")(inp=e.input)
    assert pred.calls == 3 and pred.prompt_tokens == 30 and pred.finish_reason == "stop"
    out = parse(pred.text)
    assert out.error is None
    assert out.output.decision == {"102"}
    assert list(json.loads(pred.text)) == ["claim_mapping", "explanation", "grounds",
                                           "evidence_status"]  # fmt: skip
    systems = [m[0]["content"] for m, _, _ in c.requests]
    assert systems == [modules.PARSER_INSTRUCTIONS, modules.MAPPER_INSTRUCTIONS,
                       modules.ANALYZER_INSTRUCTIONS]  # fmt: skip
    # The mapper gets the fixed prompt's input; the analyzer sees the formal check and the
    # mapper's citations with their text, not the whole art.
    assert c.requests[1][0][1]["content"] == render_input(e.input)
    assert modules.MAPPER_INSTRUCTIONS.startswith(SYSTEM)
    analyzer_user = c.requests[2][0][1]["content"]
    assert f"[{PASSAGE}]" in analyzer_user and "Indefinite (112): no. all terms" in analyzer_user


def test_a_formal_rejection_carries_no_mapping(scripted):
    scripted(R112)
    data = json.loads(modules.build("modular")(inp=_example().input).text)
    assert data["claim_mapping"] == [] and data["evidence_status"] == "not_applicable"


def test_single_call_sends_the_fixed_prompt(scripted):
    c = scripted(R102)
    e = _example()
    pred = modules.build("single")(inp=e.input)
    messages, schema, max_tokens = c.requests[0]
    assert messages == [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": render_input(e.input)}]  # fmt: skip
    assert schema == generation_schema(e.input.limitations) and max_tokens == 3072
    assert pred.calls == 1 and parse(pred.text).error is None


def test_a_cut_off_stage_is_an_unreadable_output(scripted):
    scripted(R102, cut_off="mapper")
    pred = modules.build("modular")(inp=_example().input)
    assert pred.calls == 2 and pred.finish_reason == "length" and pred.error
    assert parse(pred.text).error.startswith("json")
    assert feedback.score_example(_example(), pred.text) == 0.0
    assert "cut off" in feedback.feedback(_example(), pred.text)


def test_instructions_can_be_replaced_and_read_back(scripted):
    c = scripted(R102)
    new = {"parser.predict": "P", "mapper.predict": "M", "analyzer.predict": "A"}
    program = modules.build("modular", instructions=new)
    assert modules.get_instructions(program) == new
    program(inp=_example().input)
    assert [m[0]["content"] for m, _, _ in c.requests] == ["P", "M", "A"]
    with pytest.raises(AssertionError):
        modules.build("modular", instructions={"parser.predict": "P"})


def test_client_caches_and_counts(tmp_path, scripted):
    path = tmp_path / "cache.jsonl"
    c = scripted(R102, cache_path=path)
    program = modules.build("modular")
    program(inp=_example().input)
    program(inp=_example().input)
    assert c.usage["calls"] == 3 and c.usage["cached_calls"] == 3 and len(c.requests) == 3
    again = scripted(R102, cache_path=path)
    program(inp=_example().input)
    assert again.usage["calls"] == 0 and again.requests == []


def test_score_weighs_the_decision_most_and_skips_parts_that_do_not_apply():
    e = _example()
    right = json.dumps({"claim_mapping": [{"limitation": e.input.limitations[0], "disclosed": True,
                                           "document_id": DOC, "passage_ids": [PASSAGE]}],
                        "explanation": "x", "grounds": R102,
                        "evidence_status": "supported"})  # fmt: skip
    assert feedback.score_example(e, right) == 1.0
    wrong_ground = right.replace('"102"', '"103"')
    p = feedback.parts(e, wrong_ground)
    assert p["decision"] == 0.0 and p["citations"] == 1.0
    assert 0 < feedback.score_example(e, wrong_ground) < 0.31
    formal = json.dumps({"claim_mapping": [], "explanation": "x", "grounds": R112,
                         "evidence_status": "not_applicable"})  # fmt: skip
    assert feedback.parts(e, formal)["citations"] is None
    both = json.dumps({"claim_mapping": [], "explanation": "x", "grounds": R102 + R112,
                       "evidence_status": "unsupported"})  # fmt: skip
    assert feedback.parts(e, both)["decision"] == 0.5


def test_feedback_names_the_error_and_the_bad_citations():
    e = _example()
    bad = json.dumps({"claim_mapping": [{"limitation": e.input.limitations[0], "disclosed": True,
                                         "document_id": DOC, "passage_ids": ["nope:1"]}],
                      "explanation": "x", "grounds": [{"statute": "103", "references": ["X9"]}],
                      "evidence_status": "supported"})  # fmt: skip
    everything = feedback.feedback(e, bad)
    assert "Examiner's decision: rejected under 102 over 20130173955." in everything
    assert "anticipation" in everything
    assert "X9, which is not a document in the input" in everything
    assert "passage nope:1, which is not in the input" in everything
    assert "marked disclosed without a valid passage" in everything
    assert '"supported", but not every limitation' in everything
    mapper = feedback.feedback(e, bad, "mapper")
    assert "nope:1" in mapper and "anticipation" not in mapper
    analyzer = feedback.feedback(e, bad, "analyzer")
    assert "anticipation" in analyzer and "nope:1" not in analyzer
    allowed = json.dumps({"claim_mapping": [], "explanation": "", "grounds": [],
                          "evidence_status": "not_applicable"})  # fmt: skip
    assert "false allowance" in feedback.feedback(e, allowed, "parser")
    assert feedback.stage_of("mapper.predict") == "mapper" and feedback.stage_of("predict") is None


def test_balanced_sample_is_even_and_keeps_applications_apart():
    base = _example()

    def variant(i, grounds):
        ifw = f"IFW{i}"
        prov = base.provenance.model_copy(update={
            "application_id": f"A{i // 2}", "office_action_id": ifw,
            "decision_source": "rejection_statement" if grounds else "allowed"})  # fmt: skip
        target = base.target.model_copy(update={
            "grounds": grounds, "claim_mapping": [],
            "evidence_status": "supported" if grounds and grounds[0].statute in ("102", "103")
            else "not_applicable"})  # fmt: skip
        return base.model_copy(update={"example_id": f"{ifw}:{base.input.claim.number}",
                                       "provenance": prov, "target": target})  # fmt: skip

    ground = type(base.target.grounds[0])
    kinds = [[ground(statute="102", references=[DOC])], [ground(statute="103", references=[DOC])],
             [ground(statute="112")], [ground(statute="101")], []]  # fmt: skip
    pool = [variant(i, kinds[i % 5]) for i in range(100)]
    first = feedback.balanced_sample(pool, 3, seed=0)
    assert len(first) == 15
    apps = [e.provenance.application_id for e in first]
    assert len(set(apps)) == 15
    assert first == feedback.balanced_sample(pool, 3, seed=0)
    second = feedback.balanced_sample(pool, 3, seed=1, exclude_applications=set(apps))
    assert not set(apps) & {e.provenance.application_id for e in second}


def test_gepa_rewrites_an_instruction_and_keeps_the_better_program(scripted):
    """The whole loop with a scripted task model and a scripted reflection model."""

    class Obedient(Scripted):
        def _complete(self, messages, schema, max_tokens):
            self.grounds = R102 if "ANTICIPATED" in messages[0]["content"] else []
            return super()._complete(messages, schema, max_tokens)

    client.configure(Obedient([]))
    e = _example()
    data = [dspy.Example(inp=e.input, example=e).with_inputs("inp") for _ in range(4)]
    reflection = dspy.utils.DummyLM([{"new_instruction": "ANTICIPATED. Reject under 102."}] * 30,
                                    adapter=dspy.JSONAdapter())  # fmt: skip
    gepa = dspy.GEPA(metric=feedback.metric, max_metric_calls=60, reflection_lm=reflection,
                     reflection_minibatch_size=2, num_threads=1, track_stats=True,
                     seed=0)  # fmt: skip
    best = gepa.compile(modules.build("modular"), trainset=data, valset=data)
    scores = best.detailed_results.val_aggregate_scores
    assert scores[0] < 0.5 and max(scores) == 1.0
    assert "ANTICIPATED" in modules.get_instructions(best)["analyzer.predict"]


def test_server_failure_is_an_unreadable_output_and_not_cached(monkeypatch):
    class Response:
        status_code, text = 500, "Internal server error"

    c = client.VLLMServerClient("http://localhost:1/v1", "m")
    posts = []
    monkeypatch.setattr(c._session, "post", lambda *a, **k: posts.append(1) or Response())
    done = c.complete([{"role": "user", "content": "x"}], None, 8)
    assert (done.text, done.finish_reason, len(posts)) == ("", "error", 2)
    c.complete([{"role": "user", "content": "x"}], None, 8)
    assert len(posts) == 4 and c.usage["calls"] == 0
