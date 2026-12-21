import Plate from "../Plate";
import { CLASSES, STATUTES, VARIANTS, pct, useResults } from "../lib";
import { ClaimRow, Loading, Title } from "../parts";
import type { IndexItem } from "../types";

export default function Home({ index }: { index: IndexItem[] | null }) {
  const results = useResults();
  if (!index || !results) return <Loading />;
  const test = results.benchmark.Test;
  const total = (test.examples + results.benchmark.OOD.examples).toLocaleString("en-US");
  // Three claims to start from: the versions split, all right, all wrong. Each has passages
  // to read, and the three have different decisions.
  const pick = (n: number, decision: string) =>
    index.find((x) => Object.values(x.right).filter(Boolean).length === n && x.decision[0] === decision && x.passages > 6);
  const featured = [pick(3, "103"), pick(6, "102"), pick(0, "no_rejection")].filter((x): x is IndexItem => !!x);
  const none = test.agreement.variants_right["0"] / test.examples;
  const right = (k: "A" | "C" | "D") => pct(test.variants[k].exact_match[0]);

  return (
    <>
      <Title>Introduction</Title>
      <Plate />

      <section className="lede">
        <div className="tags">A research project · Results and real examples</div>
        <h2>Can a small AI model examine a patent claim?</h2>
        <p className="lede-first">
          When someone applies for a patent, an examiner at the patent office reads each claim and compares it with
          earlier documents. If the invention is already described there, the claim is rejected.
        </p>
        <p>
          This project asks a small open AI model to do the same job, and to show its evidence: which paragraph of
          which earlier document supports each part of its decision. Then it asks what makes the model better at it:
          better instructions, or training it on examples.
        </p>
      </section>

      <section>
        <div className="section-head">
          <h3>Why this project</h3>
          <span>The purpose</span>
        </div>
        <div className="findings three">
          <div>
            <b>A decision is only useful with its evidence.</b>
            <p>
              An examiner cannot just say &ldquo;rejected&rdquo;. They must point to where the earlier documents show
              the invention. So this project does not only ask whether an AI model reaches the right decision. It
              asks whether the model can show its sources, and it checks every one.
            </p>
          </div>
          <div>
            <b>A small model that anyone can run.</b>
            <p>
              Patent applications are confidential before they are published. A small open model can run on a
              single machine, without sending a draft to an outside service. The question is how good such a model
              can get.
            </p>
          </div>
          <div>
            <b>Two ways to improve a model, compared fairly.</b>
            <p>
              You can rewrite a model&rsquo;s instructions, which is cheap, or train it on thousands of examples,
              which is costly. This project runs both on the same claims, with the same evidence and the same
              scoring, to see what each one buys.
            </p>
          </div>
        </div>
        <p className="explain">
          It is a research project, not a product. It measures how far a small model gets on a real legal task, and
          it reports the failures alongside the successes.
        </p>
      </section>

      <section>
        <div className="section-head">
          <h3>How it works</h3>
          <span>Four steps</span>
        </div>
      </section>
      <section className="steps4">
        <div>
          <span className="label">1 · The input</span>
          <b>One claim, and the earlier documents</b>
          <p>
            A claim is one sentence that defines an invention. The model gets one claim and up to 16 passages from
            the documents the examiner compared it with (the &ldquo;prior art&rdquo;).
          </p>
        </div>
        <div>
          <span className="label">2 · The answer</span>
          <b>A decision, with evidence</b>
          <p>
            The model allows the claim or rejects it for a stated reason. It splits the claim into parts and points
            to the passage that shows each part. Then it explains itself.
          </p>
        </div>
        <div>
          <span className="label">3 · The check</span>
          <b>Compared with the real examiner</b>
          <p>
            Every claim here was decided by a US patent examiner. The model&rsquo;s decision is compared with theirs,
            and every passage it points to is checked: does it exist, and is it about that part of the claim?
          </p>
        </div>
        <div>
          <span className="label">4 · The experiment</span>
          <b>Six versions of one model</b>
          <p>
            The same model, Qwen3-8B, set up six ways, from plain instructions to further training. All six decide
            the same {total} claims, none of which they trained on.
          </p>
        </div>
      </section>

      <section>
        <div className="section-head">
          <h3>The five possible decisions</h3>
          <span>The § numbers are sections of US patent law</span>
        </div>
        <div className="defs">
          {CLASSES.map((c) => (
            <div key={c}>
              <b>{STATUTES[c].short}</b>
              <span className="def-word">{STATUTES[c].word}</span>
              <span>{STATUTES[c].long.replace(/^[^:]+: /, "").replace(/^./, (x) => x.toUpperCase())}.</span>
            </div>
          ))}
        </div>
        <p className="explain">A claim can be rejected for more than one reason at once, such as §102 + §112.</p>
      </section>

      <section>
        <div className="section-head">
          <h3>The six versions</h3>
          <span>Same decision as the examiner, on test claims</span>
        </div>
        <div className="versions">
          {VARIANTS.map((v) => {
            const s = test.variants[v.key].exact_match[0] ?? 0;
            return (
              <div key={v.key}>
                <span className="big-key">{v.key}</span>
                <span className="version-name">
                  <b>{v.name}</b>
                  <em>{v.kind}</em>
                </span>
                <span className="version-plain">{v.plain}</span>
                <span className="bar-track">
                  <span className={`bar-fill ${v.key === "D" ? "best" : ""}`} style={{ width: `${(100 * s) / 0.7}%` }} />
                </span>
                <b className="version-score">{pct(s)}</b>
              </div>
            );
          })}
        </div>
      </section>

      <section>
        <div className="section-head">
          <h3>What we found</h3>
          <a href="#/results">All results →</a>
        </div>
        <div className="findings">
          <div>
            <span className="label">1</span>
            <b>Training on examples helps most.</b>
            <p>
              With instructions alone the model matches the examiner on {right("A")} of claims. After training on
              20,851 decided claims (version D) it matches on {right("D")}.
            </p>
          </div>
          <div>
            <span className="label">2</span>
            <b>Better instructions help a little.</b>
            <p>
              Automatically rewritten instructions (version C) teach the model to spot two rarer kinds of rejection,
              but it matches the examiner on fewer claims overall ({right("C")}). And they add nothing to a model
              that is already trained.
            </p>
          </div>
          <div>
            <span className="label">3</span>
            <b>The model does read the documents.</b>
            <p>
              Replace the passages with text from an unrelated application and the trained model&rsquo;s score
              (macro-F1) falls from 0.46 to 0.20. Its decisions come from the evidence, not from guessing.
            </p>
          </div>
          <div>
            <span className="label">4</span>
            <b>The task is still hard.</b>
            <p>
              The best version disagrees with the examiner on {pct(1 - (test.variants.D.exact_match[0] ?? 0))} of
              claims. On {pct(none)} of claims, all six versions do.
            </p>
          </div>
        </div>
      </section>

      <section>
        <div className="section-head">
          <h3>Start with a real claim</h3>
          <a href="#/claims">All {index.length} claims →</a>
        </div>
        <p className="explain">
          Each row is one claim. The six circles are versions A to F. A filled circle means that version reached the
          examiner&rsquo;s decision. Open a claim to read the evidence side by side.
        </p>
        {featured.map((item) => (
          <ClaimRow key={item.id} item={item} />
        ))}
        <a className="cta flush" href="#/claims">
          Read the claims
        </a>
      </section>

      <section className="doors">
        <a href="#/results">
          <span className="label">Next</span>
          <b>Results</b>
          <span>How the six versions compare, on familiar and on unseen fields, and what each costs.</span>
        </a>
        <a href="#/method">
          <span className="label">Background</span>
          <b>Method</b>
          <span>How it was built, a glossary of the terms, and what the numbers do not show.</span>
        </a>
      </section>
    </>
  );
}
