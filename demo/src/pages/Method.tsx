import { VARIANTS } from "../lib";
import { Title } from "../parts";

const STEPS = [
  ["Data", "10,588 first office actions from the USPTO, parsed into one record per claim: the claim, the examiner's decision, and the paragraphs the examiner pointed to. 28,348 examples, split by patent family so no invention is on both sides."],
  ["Evidence", "Each claim is shown up to 16 passages from the documents cited in its office action, under a fixed budget of 2,500 tokens. Every variant sees the same passages."],
  ["Output", "One JSON object under a grammar: a mapping from each limitation to a passage, an explanation, the grounds, and how well the evidence supports them. Greedy decoding, thinking off."],
  ["Fine-tuning", "QLoRA on 20,851 training claims (SFT), then DPO on 4,052 preference pairs built from corrupted targets and from the SFT model's own mistakes."],
  ["Prompt optimization", "A three-stage DSPy pipeline: a formal check, an evidence mapper, a rejection analyzer. GEPA rewrites its instructions, with Qwen3-8B itself as the model that reflects on failures."],
  ["Scoring", "Macro-F1 over the five decision classes, the share of whole decisions that match the examiner, and citation checks. Intervals come from resampling whole applications."],
];

const LIMITS = [
  ["The model is handed the examiner's documents.", "It never has to find the prior art itself. That makes the task easier than real examination."],
  ["Macro-F1 rewards flagging rare grounds.", "A version can gain macro-F1 while matching the examiner on fewer claims. Both measures are shown."],
  ["The citation check compares words, not meaning.", "It tests that a passage exists and shares words with the limitation. It cannot tell whether the passage truly discloses it."],
  ["One run of everything.", "One training run per adapter. A second GEPA search with another seed found no improvement."],
  ["Labels were audited by models, not by a patent professional.", "An audit of an early build found the decision right in 155 of 170 examples."],
  ["Version F is not a separate result.", "The instruction search kept E's own instruction, so F is E again, run a second way."],
];

const GLOSSARY = [
  ["Claim", "One numbered sentence in a patent application that defines what the invention is. Each claim is examined on its own."],
  ["Limitation", "One part of a claim: a feature or step the invention must have. A claim is rejected as not new only if every limitation is found in one earlier document."],
  ["Prior art", "Earlier documents, mostly older patents and applications, that the examiner compares the claim with."],
  ["Passage", "One paragraph of a prior-art document, shown to the model with its paragraph number, such as [0042]."],
  ["Examiner", "The patent office employee who decides each claim. Their decision is the reference answer here."],
  ["Office action", "The letter in which the examiner states the decision on every claim and the reasons."],
  ["§102, §103, §112, §101", "Sections of US patent law, used as names for the reasons to reject: not new, obvious, unclear, not eligible."],
  ["Qwen3-8B", "An open AI language model with 8 billion parameters, small enough to run on one GPU."],
  ["Zero-shot, few-shot", "Asking the model with instructions only, or with instructions plus a few worked examples."],
  ["Fine-tuning (SFT, QLoRA)", "Training the model further on examples of the task. QLoRA is a memory-saving way to do it."],
  ["DPO", "A second round of training on pairs of answers, one better and one worse, to teach a preference."],
  ["GEPA", "A search that rewrites the model's instructions automatically, keeping the versions that score best."],
  ["Test and OOD", "Two sets of claims the model never trained on. Test claims are from familiar technology fields. OOD (out of distribution) claims are from fields it never saw."],
  ["Macro-F1", "A score from 0 to 1. It measures each of the five decisions separately and averages them, so rare decisions count as much as common ones."],
  ["Citation precision", "Of the passages the model points to, the share that exist and are about the right part of the claim."],
];

export default function Method() {
  return (
    <>
      <Title>Method</Title>
      <section className="prose-grid">
        <h3>How it works</h3>
        <ol className="steps">
          {STEPS.map(([name, text], i) => (
            <li key={name}>
              <span className="label">{String(i + 1).padStart(2, "0")}</span>
              <b>{name}</b>
              <p>{text}</p>
            </li>
          ))}
        </ol>
      </section>
      <section className="prose-grid" id="glossary">
        <h3>Glossary</h3>
        <ul className="limits">
          {GLOSSARY.map(([head, text]) => (
            <li key={head}>
              <b>{head}</b>
              <p>{text}</p>
            </li>
          ))}
        </ul>
      </section>
      <section className="prose-grid">
        <h3>The six versions</h3>
        <div className="variants-table">
          {VARIANTS.map((v) => (
            <div key={v.key}>
              <span className="big-key">{v.key}</span>
              <b>{v.name}</b>
              <span>{v.plain}</span>
              <span>{v.weights} · {v.prompt}</span>
            </div>
          ))}
        </div>
      </section>
      <section className="prose-grid">
        <h3>What the numbers do not show</h3>
        <ul className="limits">
          {LIMITS.map(([head, text]) => (
            <li key={head}>
              <b>{head}</b>
              <p>{text}</p>
            </li>
          ))}
        </ul>
      </section>
      <section className="prose-grid">
        <h3>This demo</h3>
        <p className="plain">
          The 96 claims here are a fixed random sample of the held-out sets, the same number per decision class, drawn
          without looking at how any variant did. The outputs are the ones the benchmark scored. Nothing is generated
          in your browser.
        </p>
      </section>
    </>
  );
}
