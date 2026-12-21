import { useState } from "react";
import { CLASSES, STATUTES, VARIANTS, f3, pct, useResults } from "../lib";
import { Loading, Title, Toggle } from "../parts";
import type { Stat, VariantKey, VariantStats } from "../types";

type Metric = "macro_f1" | "exact_match" | "false_rejection_rate" | "false_allowance_rate" | "citation_precision";
const METRICS: Record<Metric, { name: string; note: string; max: number; lower?: boolean }> = {
  exact_match: { name: "Same decision as the examiner", note: "The share of claims where the model's decision is exactly the examiner's. Higher is better.", max: 0.7 },
  macro_f1: { name: "Macro-F1", note: "A score from 0 to 1 that averages how well each of the five decisions is recognised, so a rare decision counts as much as a common one. Higher is better.", max: 0.6 },
  false_rejection_rate: { name: "Wrongly rejected", note: "Of the claims the examiner allowed, the share the model rejects. Lower is better.", max: 1, lower: true },
  false_allowance_rate: { name: "Wrongly allowed", note: "Of the claims the examiner rejected, the share the model allows. Lower is better.", max: 1, lower: true },
  citation_precision: { name: "Citations that hold up", note: "Of the passages the model points to, the share that exist in its input and share words with the part of the claim they are cited for. Higher is better.", max: 1 },
};
const LATENCY: Record<VariantKey, string> = {
  A: "gpu-base-single-server", B: "gpu-base-few-shot-server", C: "gpu-base-gepa",
  D: "gpu-sft-single-server", E: "gpu-dpo-single-server", F: "gpu-dpo-gepa-single",
};
const BUILD_HOURS: Record<VariantKey, number> = { A: 0, B: 0, C: 0.5, D: 14.4, E: 28.7, F: 29.7 };
const CONDITIONS = [
  ["full", "Normal", "Up to 16 passages from the earlier documents"],
  ["retrieved", "Passages picked by keyword search only", "Without using the paragraphs the examiner pointed to"],
  ["half", "Half as many passages", "8 passages"],
  ["no_passages", "No passages", "Only the documents' numbers and titles"],
  ["swapped_text", "Wrong text", "The passages replaced by text from an unrelated application"],
] as const;

function Bar({ stat, max, best }: { stat: Stat; max: number; best?: boolean }) {
  const [v, lo, hi] = stat;
  if (v === null) return <span className="bar-track" />;
  return (
    <span className="bar-track" title={`${f3(v)} (95% interval ${f3(lo)} to ${f3(hi)})`}>
      <span className={`bar-fill ${best ? "best" : ""}`} style={{ width: `${(100 * v) / max}%` }} />
      <span className="bar-ci" style={{ left: `${(100 * lo) / max}%`, width: `${(100 * (hi - lo)) / max}%` }} />
    </span>
  );
}

export default function Results() {
  const results = useResults();
  const [split, setSplit] = useState<"Test" | "OOD">("Test");
  const [metric, setMetric] = useState<Metric>("exact_match");
  if (!results) return <Loading />;
  const bench = results.benchmark[split];
  const m = METRICS[metric];
  const values = VARIANTS.map((v) => bench.variants[v.key][metric][0] ?? 0);
  const best = m.lower ? Math.min(...values) : Math.max(...values);
  const agree = bench.agreement.variants_right;
  const share = (keys: string[]) => keys.reduce((n, k) => n + agree[k], 0) / bench.examples;

  return (
    <>
      <Title kicker={`${bench.examples.toLocaleString("en-US")} claims · ${bench.applications} applications`}>Results</Title>
      <p className="explain">
        Every version of the model decided the same claims, none of which it had trained on. Its decisions are
        compared with the real examiner&rsquo;s. Pick a set of claims and a way of measuring.
      </p>
      <div className="filters two">
        <Toggle label="Claims from" value={split} onChange={setSplit}
          options={[["Test", "Familiar fields (test)"], ["OOD", "Unseen fields (OOD)"]] as const} />
        <Toggle label="Measure" value={metric} onChange={setMetric}
          options={(Object.keys(METRICS) as Metric[]).map((k) => [k, METRICS[k].name] as const)} />
      </div>

      <section className="chart">
        <p className="chart-note">
          {m.note} {split === "OOD" ? "These claims are from chemistry, materials and biotechnology, fields the model never trained on." : "These claims are new inventions in the same technology fields the model trained on."}
        </p>
        {VARIANTS.map((v) => {
          const s = bench.variants[v.key][metric];
          return (
            <div className="chart-row" key={v.key}>
              <span className="big-key">{v.key}</span>
              <span className="chart-name">
                <b>{v.name}</b>
                <span>{v.weights}</span>
              </span>
              <Bar stat={s} max={m.max} best={s[0] === best} />
              <span className="chart-value">
                <b>{metric === "macro_f1" || metric === "citation_precision" ? f3(s[0]) : pct(s[0])}</b>
                <span>{f3(s[1])} to {f3(s[2])}</span>
              </span>
            </div>
          );
        })}
        <p className="chart-foot">
          The fine line on each bar is the 95% interval: the range the score would likely fall in on another sample
          of claims. The green bar is the best. F answers almost exactly as E does, because the automatic rewriting
          kept E&rsquo;s instruction.
        </p>
      </section>

      <section>
        <div className="section-head"><h3>How well each decision is recognised</h3><span>F1 score, 0 to 1 · green is the best in a column</span></div>
        <div className="grid-table" style={{ ["--cols" as string]: 5 }}>
          <div className="gt-head">
            <span />
            {CLASSES.map((c) => (
              <span key={c}><span className="gt-full">{STATUTES[c].short} · {STATUTES[c].word}</span><span className="gt-mini">{STATUTES[c].short.startsWith("§") ? STATUTES[c].short : "Allow"}</span><em>{bench.variants.A.support[c]} claims</em></span>
            ))}
          </div>
          {VARIANTS.map((v) => {
            const s: VariantStats = bench.variants[v.key];
            return (
              <div className="gt-row" key={v.key}>
                <span><b>{v.key}</b> {v.name}</span>
                {CLASSES.map((c) => {
                  const top = Math.max(...VARIANTS.map((x) => bench.variants[x.key].f1[c][0] ?? 0));
                  return (
                    <span key={c} className={s.f1[c][0] === top && top > 0 ? "top" : ""}>
                      {(s.f1[c][0] ?? 0).toFixed(2)}
                      <i style={{ width: `${100 * (s.f1[c][0] ?? 0)}%` }} />
                    </span>
                  );
                })}
              </div>
            );
          })}
        </div>
      </section>

      <section className="figures">
        <div><span className="label">No version right</span><b>{pct(share(["0"]))}</b><span>Claims where all six differ from the examiner.</span></div>
        <div><span className="label">One or two versions right</span><b>{pct(share(["1", "2"]))}</b><span>&nbsp;</span></div>
        <div><span className="label">Three or four right</span><b>{pct(share(["3", "4"]))}</b><span>&nbsp;</span></div>
        <div><span className="label">Five or six right</span><b>{pct(share(["5", "6"]))}</b><span>At least one version is right on {pct(bench.agreement.any_right)} of claims.</span></div>
      </section>

      <section>
        <div className="section-head"><h3>Does the model really read the documents?</h3><span>Macro-F1 when the passages are changed</span></div>
        <div className="grid-table" style={{ ["--cols" as string]: 3 }}>
          <div className="gt-head">
            <span />
            <span>Zero-shot</span><span>QLoRA SFT</span><span>SFT + DPO</span>
          </div>
          {CONDITIONS.map(([key, name, note]) => (
            <div className="gt-row" key={key}>
              <span><b>{name}</b><em>{note}</em></span>
              {(["base", "sft", "dpo"] as const).map((model) => {
                const v = results.evidence[model][key][0] ?? 0;
                return (
                  <span key={model}>
                    {v.toFixed(3)}
                    <i style={{ width: `${(100 * v) / 0.5}%` }} />
                  </span>
                );
              })}
            </div>
          ))}
        </div>
        <p className="chart-foot">
          Give the model the wrong text, or none, and its score collapses. So its decisions do come from reading the
          documents, not from guessing. How the passages are picked matters far less. Measured on a separate set of
          1,597 claims.
        </p>
      </section>

      <section>
        <div className="section-head"><h3>What each version costs</h3><span>On one A100 GPU</span></div>
        <div className="grid-table cost" style={{ ["--cols" as string]: 4 }}>
          <div className="gt-head">
            <span />
            <span>GPU hours to build it</span><span>Words read per claim (tokens)</span><span>Seconds to answer one claim</span><span>Claims per minute in bulk</span>
          </div>
          {VARIANTS.map((v) => {
            const lat = results.latency[LATENCY[v.key]];
            return (
              <div className="gt-row" key={v.key}>
                <span><b>{v.key}</b> {v.name}</span>
                <span>{BUILD_HOURS[v.key]}</span>
                <span>{results.benchmark.Test.variants[v.key].prompt_tokens_per_claim.toLocaleString("en-US")}</span>
                <span>{lat.one_at_a_time.seconds_p50.toFixed(1)}</span>
                <span>{Math.round(lat["64_at_a_time"].claims_per_minute)}</span>
              </div>
            );
          })}
        </div>
      </section>
    </>
  );
}
