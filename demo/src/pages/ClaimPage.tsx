import { useEffect, useMemo, useRef, useState } from "react";
import {
  KEYS, STATUTES, VARIANTS, contentWords, decisionLabel, documentLabel, go, hashQuery, sharedRuns, useClaim,
} from "../lib";
import { Loading, Title } from "../parts";
import type { Cite, Claim, IndexItem, VariantKey } from "../types";

const CITE_NOTE: Record<Cite["status"], string> = {
  ok: "In the input, and shares words with the limitation",
  weak: "In the input, but shares almost no words with the limitation",
  wrong_document: "Belongs to a different document than the one cited",
  missing: "Not in the input: the model cited a passage it was never shown",
};

export default function ClaimPage({ id, index }: { id: string; index: IndexItem[] | null }) {
  const claim = useClaim(id);
  // A link can open a variant and hold a limitation: #/claims/<id>?v=E&l=2
  const [variant, setVariant] = useState<VariantKey>(() => {
    const v = hashQuery().get("v")?.toUpperCase() as VariantKey;
    return KEYS.includes(v) ? v : "D";
  });
  const [hover, setHover] = useState<number | null>(null);
  const [locked, setLocked] = useState<number | null>(() => {
    const l = Number(hashQuery().get("l"));
    return l >= 1 ? l - 1 : null;
  });
  const first = useRef(true);
  const [guide, setGuide] = useState(() => {
    try {
      return localStorage.getItem("patent-reasoning.guide") !== "off";
    } catch {
      return true;
    }
  });
  const [pane, setPane] = useState<"reading" | "evidence">("reading");
  const evidence = useRef<HTMLDivElement>(null);
  const active = hover ?? locked;

  const position = index?.findIndex((x) => x.id === id) ?? -1;
  const prev = index && position > 0 ? index[position - 1] : null;
  const next = index && position >= 0 && position < index.length - 1 ? index[position + 1] : null;

  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    setHover(null);
    setLocked(null);
  }, [id, variant]);
  useEffect(() => {
    const q = `?v=${variant}${locked !== null ? `&l=${locked + 1}` : ""}`;
    window.history.replaceState(null, "", `#/claims/${id}${q}`);
  }, [id, variant, locked]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT" || e.metaKey || e.ctrlKey || e.altKey) return;
      const i = KEYS.indexOf(variant);
      if (e.key === "ArrowRight") setVariant(KEYS[(i + 1) % 6]);
      else if (e.key === "ArrowLeft") setVariant(KEYS[(i + 5) % 6]);
      else if (e.key === "j" && next) go(`/claims/${next.id}`);
      else if (e.key === "k" && prev) go(`/claims/${prev.id}`);
      else if (/^[a-f]$/i.test(e.key)) setVariant(e.key.toUpperCase() as VariantKey);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [variant, next, prev]);

  const result = claim?.variants[variant];
  const output = result?.output ?? null;
  const mapping = output?.mapping ?? [];

  // What the active limitation cites, and every passage this output cites at all.
  const { citedNow, citedAny, words } = useMemo(() => {
    const any = new Set(mapping.flatMap((m) => m.passages.map((p) => p.id)));
    const m = active !== null ? mapping[active] : null;
    return {
      citedAny: any,
      citedNow: new Set(m?.passages.map((p) => p.id) ?? []),
      words: m ? contentWords(m.limitation) : new Set<string>(),
    };
  }, [mapping, active]);
  const examinerCited = useMemo(
    () => new Set(claim?.examiner.mapping.flatMap((m) => m.passage_ids) ?? []),
    [claim],
  );

  // Bring the first cited passage into view inside the evidence column.
  useEffect(() => {
    if (active === null || !citedNow.size || !evidence.current) return;
    const box = evidence.current;
    const el = [...box.querySelectorAll<HTMLElement>("[data-passage]")].find((x) => citedNow.has(x.dataset.passage!));
    if (!el || box.scrollHeight <= box.clientHeight) return;
    const top = el.offsetTop - box.offsetTop - 24;
    box.scrollTo({ top, behavior: "smooth" });
  }, [active, citedNow]);

  if (!claim || !result) return <Loading />;
  const meta = VARIANTS.find((v) => v.key === variant)!;

  return (
    <>
      <Title kicker={`${claim.split} · Application ${claim.application} · Art unit ${claim.art_unit} · ${claim.mail_date}`}>
        Claim {claim.claim.number}
      </Title>

      <div className="claim-nav">
        {prev ? <a href={`#/claims/${prev.id}`}>← Previous</a> : <span />}
        <a href="#/claims">All claims</a>
        {next ? <a href={`#/claims/${next.id}`}>Next →</a> : <span />}
      </div>

      <div className="variants" role="tablist" aria-label="Version of the model">
        {VARIANTS.map((v) => {
          const r = claim.variants[v.key];
          return (
            <button key={v.key} role="tab" aria-selected={v.key === variant}
              className={`${v.key === variant ? "on" : ""} ${r.right ? "hit" : ""}`} onClick={() => setVariant(v.key)}>
              <span className="v-key">{v.key}</span>
              <span className="v-name">{v.name}</span>
              <span className="v-decision">{decisionLabel(r.decision)}</span>
              <span className="v-dot" aria-label={r.right ? "matches the examiner" : "differs from the examiner"} />
            </button>
          );
        })}
      </div>

      {guide ? (
        <div className="guide">
          <div><span className="label">1</span>Pick a version, A to F. A green dot means it reached the examiner&rsquo;s decision.</div>
          <div><span className="label">2</span>On the left: the claim, and where the model says each part of it appears in earlier documents.</div>
          <div><span className="label">3</span>On the right: those earlier documents. Hover a part of the claim to light up the passages it points to.</div>
          <button onClick={() => { setGuide(false); try { localStorage.setItem("patent-reasoning.guide", "off"); } catch { /* fine */ } }}>Got it ×</button>
        </div>
      ) : null}

      <div className="pane-switch">
        <button className={pane === "reading" ? "on" : ""} onClick={() => setPane("reading")}>Reading</button>
        <button className={pane === "evidence" ? "on" : ""} onClick={() => setPane("evidence")}>
          Evidence ({claim.prior_art.reduce((n, d) => n + d.passages.length, 0)})
        </button>
      </div>

      <div className={`exam show-${pane}`}>
        <div className="reading">
          <Verdict claim={claim} variant={variant} />

          <section className="block">
            <h4>The claim being examined <span>one sentence that defines the invention</span></h4>
            <p className="claim-text">{claim.claim.text.replace(/^\d+\s*\.\s*/, "")}</p>
            {claim.parent_claims.length ? (
              <details className="parents">
                <summary>Depends on {claim.parent_claims.map((c) => `claim ${c.number}`).join(", ")}</summary>
                {claim.parent_claims.map((c) => (
                  <p key={c.number}>{c.text}</p>
                ))}
              </details>
            ) : null}
          </section>

          <section className="block">
            <h4>
              Where {variant} finds each part of the claim
              <span>{output?.evidence_status && output.evidence_status !== "not_applicable" ? `it calls its evidence: ${output.evidence_status.replace(/_/g, " ")}` : ""}</span>
            </h4>
            {!output ? (
              <p className="quiet">The output could not be read as JSON, so it counts as wrong for every class.</p>
            ) : !mapping.length ? (
              <p className="quiet">
                Nothing to map. A §112 (unclear) or §101 (not eligible) decision is about the claim itself, not about
                earlier documents.
              </p>
            ) : (
              <ol className="mapping">
                {mapping.map((m, i) => (
                  <li key={i} className={`${active === i ? "on" : ""} ${m.disclosed ? "yes" : "no"}`}
                    onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}
                    onClick={() => { setLocked(locked === i ? null : i); if (m.passages.length) setPane("evidence"); }}>
                    <span className="m-no">{String(i + 1).padStart(2, "0")}</span>
                    <div>
                      <p className="m-text">{m.limitation}</p>
                      <div className="m-meta">
                        <span className={`m-state ${m.disclosed ? "yes" : ""}`}>
                          {m.disclosed ? "Disclosed" : "Not disclosed"}
                        </span>
                        {m.document_id ? (
                          <span className={m.document_known ? "" : "bad"}>{documentLabel(m.document_id)}</span>
                        ) : null}
                        {m.passages.map((p) => (
                          <span key={p.id} className={`chip ${p.status}`} title={CITE_NOTE[p.status]}>
                            [{p.id.split(":")[1] ?? p.id}]
                            {p.status !== "ok" ? <em>{p.status === "weak" ? "weak" : p.status === "missing" ? "not in input" : "wrong document"}</em> : null}
                          </span>
                        ))}
                        {m.disclosed && !m.passages.length ? <span className="chip missing"><em>no passage cited</em></span> : null}
                      </div>
                    </div>
                  </li>
                ))}
              </ol>
            )}
            {mapping.length ? (
              <p className="hint">
                Each row is one part of the claim (a &ldquo;limitation&rdquo;). Hover it to see the passages the model
                points to. Click to hold it. A struck-through passage number is one the model was never shown.
              </p>
            ) : null}
          </section>

          {output?.explanation ? (
            <section className="block">
              <h4>{variant}&rsquo;s explanation <span>written by the model</span></h4>
              <p className="reasoning">{output.explanation}</p>
            </section>
          ) : null}

          <section className="block">
            <h4>
              What the real examiner wrote
              <span>{claim.examiner.source === "reasons_for_allowance" ? "from the reasons for allowance" : "from the office action"}</span>
            </h4>
            {claim.examiner.text ? (
              <p className="reasoning examiner">
                {claim.examiner.text}
                {claim.examiner.text_cut ? " …" : ""}
              </p>
            ) : (
              <p className="quiet">The office action gives no reasoning for this claim on its own.</p>
            )}
          </section>

          <p className="run-meta">
            {meta.weights} · {meta.prompt} · {result.completion_tokens} tokens written
          </p>
        </div>

        <aside className="evidence" ref={evidence}>
          <div className="evidence-head">
            <h4>Earlier documents shown to the model (prior art)</h4>
            <span>
              <i className="sw cited" /> {variant} points here <i className="sw exam" /> the examiner pointed here
            </span>
          </div>
          {claim.prior_art.map((d) => (
            <div className="doc" key={d.document_id}>
              <div className="doc-head">
                <b>{documentLabel(d.document_id)}</b>
                <span>{d.title || d.kind.replace(/_/g, " ")}</span>
              </div>
              {!d.passages.length ? <p className="quiet">No text available for this document.</p> : null}
              {d.passages.map((p) => {
                const now = citedNow.has(p.passage_id);
                const cls = `${now ? "now" : ""} ${citedAny.has(p.passage_id) ? "cited" : ""} ${
                  active !== null && citedNow.size && !now ? "dim" : ""
                }`;
                return (
                  <div className={`passage ${cls}`} key={p.passage_id} data-passage={p.passage_id}>
                    <span className="p-loc">
                      {p.locator}
                      {examinerCited.has(p.passage_id) ? <i className="sw exam" title="Cited by the examiner" /> : null}
                    </span>
                    <p>
                      {now
                        ? sharedRuns(p.text, words).map((r, i) => (r.hit ? <mark key={i}>{r.text}</mark> : r.text))
                        : p.text}
                    </p>
                  </div>
                );
              })}
            </div>
          ))}
          {!claim.prior_art.length ? <p className="quiet">No prior art was cited in this action.</p> : null}
        </aside>
      </div>
    </>
  );
}

function Verdict({ claim, variant }: { claim: Claim; variant: VariantKey }) {
  const r = claim.variants[variant];
  const refs = (grounds: { statute: string; references: string[] }[]) =>
    grounds.filter((g) => g.references.length).map((g) => `${STATUTES[g.statute]?.short ?? g.statute} based on ${g.references.map(documentLabel).join(", ")}`).join(" · ");
  const long = (d: string[] | null) => (d ?? []).map((s) => STATUTES[s]?.long).join(". ");
  return (
    <div className={`verdict ${r.right ? "match" : ""}`}>
      <div>
        <span className="label">The patent examiner decided</span>
        <b>{decisionLabel(claim.examiner.decision)}</b>
        <span>{long(claim.examiner.decision)}</span>
        <span>{refs(claim.examiner.grounds)}</span>
      </div>
      <div className="verdict-eq" aria-hidden="true">{r.right ? "=" : "≠"}</div>
      <div>
        <span className="label">Version {variant} · {VARIANTS.find((v) => v.key === variant)!.name} decided</span>
        <b>{decisionLabel(r.decision)}</b>
        <span>{r.decision ? long(r.decision) : "Its answer could not be read"}</span>
        <span>{r.output ? refs(r.output.grounds) : ""}</span>
      </div>
      <div className="verdict-line">{r.right ? "Same decision as the examiner" : "Different from the examiner"}</div>
    </div>
  );
}
