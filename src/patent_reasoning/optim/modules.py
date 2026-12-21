"""The examination task as DSPy modules.

``ExaminationPipeline`` splits the one-call task into three stages, each its own model call:

- ``ClaimParser`` checks the claim, read with its parent claims, for the formal problems
  that need no prior art: indefiniteness (112) and eligibility (101).
- ``EvidenceMapper`` reads the claim against the cited art and writes the claim mapping:
  per limitation, whether it is disclosed, by which document, in which passages.
- ``RejectionAnalyzer`` sees the claim, the formal check and the mapping with the passages
  it cites, and writes the explanation, the grounds and the evidence status.

The mapper's seed instruction is the whole fixed-prompt task description, then "write only
the mapping". A mapper told only to map marks far fewer limitations as disclosed than the
same model does when it knows a decision follows, and the pipeline then allows most claims
(docs/reports/gepa.md).

The three outputs are assembled into the same JSON every other variant writes, so the same
scoring applies. ``SingleCall`` is the fixed-prompt task as a one-module program: with its
seed instruction it sends exactly the zero-shot prompt.

What stays fixed across variants: the input (same limitations, same passages), the rendering
of claim and art, greedy decoding with thinking off, and the grammar. Each stage is
constrained to its part of the generation schema, so the assembled output has the shape the
one-call schema allows. Only the instructions change: each module holds a ``dspy.Predict``
whose signature instructions are the system message, which is what GEPA rewrites.

``GrammarPredict`` is a ``dspy.Predict`` that builds its own messages and calls the task
model directly (``optim.client``) with a per-example schema, which DSPy's adapters can't
carry. It records the same trace a ``Predict`` does, so optimizers see its inputs and outputs.
"""

from __future__ import annotations

import json

import dspy

from patent_reasoning.model.output import FIELD_ORDER, generation_schema
from patent_reasoning.model.prompt import (
    SYSTEM,
    prefix,
    render_art,
    render_claim,
    render_input,
)
from patent_reasoning.optim import client
from patent_reasoning.schema import PRIOR_ART_STATUTES, ExampleInput

GROUNDS = SYSTEM[SYSTEM.index("Grounds:") : SYSTEM.index("A claim can have several grounds.")]

PARSER_INSTRUCTIONS = """\
You are a USPTO patent examiner checking one claim for formal problems, before any prior art \
is considered. You are given the claim, its limitations as a numbered list, and the claims it \
depends on.

Check two things:
- Indefiniteness (35 U.S.C. 112): a term introduced with "the" or "said" that neither this \
claim nor its parent claims introduced earlier; a relative term with nothing to measure it \
against; a limitation whose scope can't be determined; a claim that depends on itself or on a \
missing claim.
- Eligibility (35 U.S.C. 101): a claim to an abstract idea (a mathematical method, a way of \
organizing human activity, a mental process) without significantly more; software, data or a \
signal per se, not tied to a machine; a law of nature or natural phenomenon.

For each, write a short analysis that quotes the words at issue, then the verdict. Most claims \
have neither problem.

Answer with one JSON object:
{"indefinite_analysis":"<analysis>","indefinite":false,"ineligible_analysis":"<analysis>",\
"ineligible":false}"""

MAPPER_INSTRUCTIONS = (
    SYSTEM
    + """

This is the first step: write only the "claim_mapping" now, as {"claim_mapping":[...]}. The \
explanation, the grounds and the evidence status are written in a second step."""
)

ANALYZER_INSTRUCTIONS = (
    """\
You are a USPTO patent examiner writing the first office action for one claim. You are given \
the claim, a check of the claim for formal problems, the documents cited in the application, \
and an evidence mapping: for each limitation, whether the cited art discloses it, the \
reference, and the passages. Decide whether the claim is rejected, and on what grounds.

"""
    + GROUNDS
    + """\
A claim can have several grounds. An empty list of grounds means no rejection: the claim is \
allowable over the cited art. If the formal check found the claim indefinite, include a 112 \
ground; if it found it ineligible, include a 101 ground. When the mapping shows every \
limitation disclosed by the same document, the ground is 102 over that document. Use 103 when \
the limitations are spread over more than one document. Make a 102 or 103 rejection only when \
the mapping supports it; if it doesn't show a limitation, say so rather than assume it.

Answer with one JSON object, fields in this order:
- "explanation": your reasoning for the decision, in terms of the mapping and the passages.
- "grounds": the rejection grounds, each with "statute" and "references" (document IDs).
- "evidence_status": for a 102 or 103 rejection, "supported" if every limitation is mapped to \
a passage, "partially_supported" if some are, "unsupported" if none are; otherwise \
"not_applicable".

Cite only document IDs that appear in the input. The shape, with placeholder values:
{"explanation":"<reasoning>","grounds":[{"statute":"103","references":["<document ID>"]}],\
"evidence_status":"supported"}"""
)

PARSER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "indefinite_analysis": {"type": "string", "minLength": 1, "maxLength": 600},
        "indefinite": {"type": "boolean"},
        "ineligible_analysis": {"type": "string", "minLength": 1, "maxLength": 600},
        "ineligible": {"type": "boolean"},
    },
    "required": ["indefinite_analysis", "indefinite", "ineligible_analysis", "ineligible"],
}
ANALYZER_FIELDS = tuple(f for f in FIELD_ORDER if f != "claim_mapping")
MAX_TOKENS = {"parser": 1024, "mapper": 2048, "analyzer": 1536, "single": 3072}
# When set, the copy of the inputs kept for an optimizer's reflection model has each passage
# cut to this many characters. The task model always sees the full passages.
TRACE_PASSAGE_CHARS: int | None = None


def _shortened(inp: ExampleInput) -> ExampleInput:
    n = TRACE_PASSAGE_CHARS
    if n is None:
        return inp
    docs = [d.model_copy(update={"passages": [
                q.model_copy(update={"text": q.text[:n] + ("…" if len(q.text) > n else "")})
                for q in d.passages]})
            for d in inp.prior_art]  # fmt: skip
    return inp.model_copy(update={"prior_art": docs})


def mapper_schema(limitations: list[str]) -> dict:
    """One mapping entry per limitation, in order; no entries for a claim with none."""
    mapping = generation_schema(limitations)["anyOf"][0]["properties"]["claim_mapping"]
    full = mapping["anyOf"][1] if limitations else mapping
    return {"type": "object", "additionalProperties": False,
            "properties": {"claim_mapping": full}, "required": ["claim_mapping"]}  # fmt: skip


def analyzer_schema(limitations: list[str]) -> dict:
    """The generation schema after the claim mapping: the same three decision shapes."""
    variants = []
    for v in generation_schema(limitations)["anyOf"]:
        variants.append(v | {"properties": {k: v["properties"][k] for k in ANALYZER_FIELDS},
                             "required": list(ANALYZER_FIELDS)})  # fmt: skip
    return {"anyOf": variants}


class StageError(Exception):
    """A stage's output that isn't the JSON object it was asked for: cut off at the limit, or
    the server gave none."""

    def __init__(self, stage: str, completion: client.Completion):
        super().__init__(f"{stage}: unreadable output")
        self.stage, self.completion = stage, completion


class GrammarPredict(dspy.Predict):
    """A predictor whose system message is its signature's instructions and whose output is
    JSON constrained to a schema, one key per output field."""

    def forward(self, **kwargs):
        user, schema = kwargs.pop("_user"), kwargs.pop("_schema")
        max_tokens, stage = kwargs.pop("_max_tokens"), kwargs.pop("_stage")
        messages = [{"role": "system", "content": self.signature.instructions},
                    *kwargs.pop("_shots", ()),
                    {"role": "user", "content": user}]  # fmt: skip
        done = client.current().complete(messages, schema, max_tokens)
        try:
            data = json.loads(done.text)
            fields = {name: data[name] for name in self.signature.output_fields}
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            raise StageError(stage, done) from e
        pred = dspy.Prediction(**fields)
        trace = dspy.settings.trace
        if trace is not None:
            trace.append((self, dict(kwargs), pred))
        return pred, done


class ParseClaim(dspy.Signature):
    claim: str = dspy.InputField(desc="the claim, its limitations and its parent claims")
    indefinite_analysis: str = dspy.OutputField(desc="the 112 analysis")
    indefinite: bool = dspy.OutputField()
    ineligible_analysis: str = dspy.OutputField(desc="the 101 analysis")
    ineligible: bool = dspy.OutputField()


class MapEvidence(dspy.Signature):
    claim: str = dspy.InputField(desc="the claim, its limitations and its parent claims")
    prior_art: str = dspy.InputField(desc="the cited documents and their passages")
    claim_mapping: list = dspy.OutputField(desc="one entry per limitation")


class AnalyzeRejection(dspy.Signature):
    claim: str = dspy.InputField(desc="the claim, its limitations and its parent claims")
    formal_check: str = dspy.InputField(desc="the 112 and 101 check from the first stage")
    evidence: str = dspy.InputField(desc="the cited documents and the mapping with its passages")
    explanation: str = dspy.OutputField()
    grounds: list = dspy.OutputField()
    evidence_status: str = dspy.OutputField()


class Examine(dspy.Signature):
    task: str = dspy.InputField(desc="the claim and the cited prior art")
    claim_mapping: list = dspy.OutputField()
    explanation: str = dspy.OutputField()
    grounds: list = dspy.OutputField()
    evidence_status: str = dspy.OutputField()


def render_formal_check(check) -> str:
    """The first stage's verdicts and analyses, as the analyzer reads them."""

    def line(name: str, found: bool, analysis: str) -> str:
        return f"- {name}: {'yes' if found else 'no'}. {analysis.strip()}"

    return "\n".join([
        "Formal check:",
        line("Indefinite (112)", check.indefinite, check.indefinite_analysis),
        line("Ineligible (101)", check.ineligible, check.ineligible_analysis),
    ])  # fmt: skip


def render_evidence(inp: ExampleInput, mapping: list[dict]) -> str:
    """The documents in the input, then the mapping with the text of each cited passage."""
    passages = {p.passage_id: p.text.strip() for d in inp.prior_art for p in d.passages}
    lines = ["Documents cited in the application:"]
    for doc in inp.prior_art:
        title = f": {doc.title}" if doc.title else ""
        lines.append(f"- {doc.document_id} ({doc.kind.replace('_', ' ')}){title}")
    if not inp.prior_art:
        lines.append("(none)")
    lines += ["", "Evidence mapping:"]
    if not mapping:
        lines.append("(this claim has no limitations of its own)")
    for i, m in enumerate(mapping, 1):
        lines.append(f"{i}. {m['limitation']}")
        if m["disclosed"]:
            lines.append(f"   Disclosed by document {m['document_id']}.")
        else:
            lines.append("   Not disclosed by the cited art.")
        for pid in m["passage_ids"]:
            lines.append(f"   [{pid}] {passages.get(pid, '(not a passage in the input)')}")
    return "\n".join(lines)


def assemble(mapping: list[dict], explanation: str, grounds: list[dict], status: str) -> str:
    """The stage outputs as the one JSON object every variant writes. A rejection on 101 or
    112 alone carries no mapping, as in the fixed prompt and the targets."""
    art = any(g["statute"] in PRIOR_ART_STATUTES for g in grounds)
    fields = {"claim_mapping": mapping if art or not grounds else [], "explanation": explanation,
              "grounds": grounds, "evidence_status": status}  # fmt: skip
    return json.dumps({k: fields[k] for k in FIELD_ORDER}, ensure_ascii=False,
                      separators=(",", ":"))  # fmt: skip


class ClaimParser(dspy.Module):
    def __init__(self, max_tokens: int = MAX_TOKENS["parser"]):
        super().__init__()
        self.max_tokens = max_tokens
        self.predict = GrammarPredict(ParseClaim.with_instructions(PARSER_INSTRUCTIONS))

    def forward(self, inp: ExampleInput):
        claim = render_claim(inp)
        return self.predict(claim=claim, _user=claim, _schema=PARSER_SCHEMA,
                            _max_tokens=self.max_tokens, _stage="parser")  # fmt: skip


class EvidenceMapper(dspy.Module):
    def __init__(self, max_tokens: int = MAX_TOKENS["mapper"]):
        super().__init__()
        self.max_tokens = max_tokens
        self.predict = GrammarPredict(MapEvidence.with_instructions(MAPPER_INSTRUCTIONS))

    def forward(self, inp: ExampleInput):
        return self.predict(claim=render_claim(inp), prior_art=render_art(_shortened(inp)),
                            _user=render_input(inp), _schema=mapper_schema(inp.limitations),
                            _max_tokens=self.max_tokens, _stage="mapper")  # fmt: skip


class RejectionAnalyzer(dspy.Module):
    def __init__(self, max_tokens: int = MAX_TOKENS["analyzer"]):
        super().__init__()
        self.max_tokens = max_tokens
        self.predict = GrammarPredict(AnalyzeRejection.with_instructions(ANALYZER_INSTRUCTIONS))

    def forward(self, inp: ExampleInput, formal_check: str, mapping: list[dict]):
        claim = render_claim(inp)
        evidence = render_evidence(inp, mapping)
        return self.predict(claim=claim, formal_check=formal_check,
                            evidence=render_evidence(_shortened(inp), mapping),
                            _user=f"{claim}\n\n{formal_check}\n\n{evidence}",
                            _schema=analyzer_schema(inp.limitations),
                            _max_tokens=self.max_tokens, _stage="analyzer")  # fmt: skip


def _prediction(text: str, calls: list[client.Completion], error: str | None = None):
    """A program's output: the JSON text, and what its model calls cost."""
    return dspy.Prediction(
        text=text, error=error, calls=len(calls),
        prompt_tokens=sum(c.prompt_tokens for c in calls),
        completion_tokens=sum(c.completion_tokens for c in calls),
        seconds=sum(c.seconds for c in calls),
        finish_reason=next((c.finish_reason for c in calls if c.finish_reason != "stop"), "stop"),
    )  # fmt: skip


class ExaminationPipeline(dspy.Module):
    """ClaimParser, then EvidenceMapper, then RejectionAnalyzer."""

    def __init__(self, max_tokens: dict[str, int] | None = None):
        super().__init__()
        limits = MAX_TOKENS | (max_tokens or {})
        self.parser = ClaimParser(limits["parser"])
        self.mapper = EvidenceMapper(limits["mapper"])
        self.analyzer = RejectionAnalyzer(limits["analyzer"])

    def forward(self, inp: ExampleInput):
        calls: list[client.Completion] = []
        try:
            check, done = self.parser(inp=inp)
            calls.append(done)
            mapped, done = self.mapper(inp=inp)
            calls.append(done)
            decided, done = self.analyzer(inp=inp, formal_check=render_formal_check(check),
                                          mapping=mapped.claim_mapping)  # fmt: skip
            calls.append(done)
        except StageError as e:
            # The cut-off text stands as the output: unreadable, like any other variant's.
            return _prediction(e.completion.text, [*calls, e.completion], error=str(e))
        text = assemble(mapped.claim_mapping, decided.explanation, decided.grounds,
                        decided.evidence_status)  # fmt: skip
        return _prediction(text, calls)


class SingleCall(dspy.Module):
    """The whole task in one call, as the fixed-prompt variants do it. ``shots`` are
    demonstrations (input, output) placed before the example, as the few-shot variant has."""

    def __init__(self, max_tokens: dict[str, int] | None = None, shots=()):
        super().__init__()
        self.shots = prefix(shots=shots)[1:]
        self.max_tokens = (MAX_TOKENS | (max_tokens or {}))["single"]
        self.predict = GrammarPredict(Examine.with_instructions(SYSTEM))

    def forward(self, inp: ExampleInput):
        user = render_input(inp)
        try:
            _, done = self.predict(task=render_input(_shortened(inp)), _user=user,
                                   _schema=generation_schema(inp.limitations),
                                   _max_tokens=self.max_tokens, _stage="single",
                                   _shots=self.shots)  # fmt: skip
        except StageError as e:
            return _prediction(e.completion.text, [e.completion], error=str(e))
        return _prediction(done.text, [done])


PROGRAMS = {"modular": ExaminationPipeline, "single": SingleCall}


def build(name: str, max_tokens: dict[str, int] | None = None,
          instructions: dict[str, str] | None = None) -> dspy.Module:  # fmt: skip
    """The program ``name`` with its seed instructions, or with ``instructions`` (predictor
    name to text, as ``get_instructions`` returns them)."""
    program = PROGRAMS[name](max_tokens)
    if instructions:
        names = {n for n, _ in program.named_predictors()}
        assert set(instructions) == names, f"instructions for {sorted(instructions)}, not {names}"
        for n, predictor in program.named_predictors():
            predictor.signature = predictor.signature.with_instructions(instructions[n])
    return program


def get_instructions(program: dspy.Module) -> dict[str, str]:
    return {n: p.signature.instructions for n, p in program.named_predictors()}
