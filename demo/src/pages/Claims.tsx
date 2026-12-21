import { useMemo, useState } from "react";
import { CLASSES, KEYS, STATUTES } from "../lib";
import { ClaimRow, Loading, Title, Toggle } from "../parts";
import type { IndexItem } from "../types";

type Split = "all" | "Test" | "OOD";
type Outcome = "any" | "all" | "none" | "split" | "sft";

export default function Claims({ index }: { index: IndexItem[] | null }) {
  const [split, setSplit] = useState<Split>("all");
  const [decision, setDecision] = useState("all");
  const [outcome, setOutcome] = useState<Outcome>("any");
  const [query, setQuery] = useState("");

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (index ?? []).filter((x) => {
      const n = KEYS.filter((k) => x.right[k]).length;
      return (
        (split === "all" || x.split === split) &&
        (decision === "all" || x.decision.includes(decision)) &&
        (outcome === "any" ||
          (outcome === "all" && n === 6) ||
          (outcome === "none" && n === 0) ||
          (outcome === "split" && n > 0 && n < 6) ||
          (outcome === "sft" && x.right.D)) &&
        (!q || x.preview.toLowerCase().includes(q) || x.application.includes(q))
      );
    });
  }, [index, split, decision, outcome, query]);

  if (!index) return <Loading />;
  return (
    <>
      <Title kicker={`${shown.length} of ${index.length}`}>Claims</Title>
      <div className="filters">
        <Toggle label="Set" value={split} onChange={setSplit}
          options={[["all", "All"], ["Test", "Test"], ["OOD", "OOD"]] as const} />
        <Toggle label="Examiner decided" value={decision} onChange={setDecision}
          options={[["all", "All"], ...CLASSES.map((c) => [c, STATUTES[c].short] as const)]} />
        <Toggle label="Versions" value={outcome} onChange={setOutcome}
          options={[["any", "Any"], ["all", "All right"], ["split", "Disagree"], ["none", "All wrong"], ["sft", "D right"]] as const} />
        <label className="search">
          <span className="label">Search</span>
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="a word in the claim, or an application number" />
        </label>
      </div>
      <p className="explain">
        Each row is one claim from a real patent application. The six circles are the six versions of the model. A
        filled circle means that version reached the same decision as the patent examiner. Open a claim to see why.
      </p>
      <div className="legend">
        <span className="mark hit">A</span> same decision as the examiner <span className="mark">A</span> different
        <span className="legend-keys">A zero-shot · B few-shot · C pipeline + GEPA · D SFT · E SFT + DPO · F hybrid</span>
      </div>
      {shown.map((item) => (
        <ClaimRow key={item.id} item={item} />
      ))}
      {!shown.length ? <p className="empty">No claim matches these filters.</p> : null}
    </>
  );
}
