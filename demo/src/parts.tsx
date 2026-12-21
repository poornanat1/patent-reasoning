import type { ReactNode } from "react";
import { KEYS, STATUTES, VARIANTS, decisionLabel } from "./lib";
import type { IndexItem, VariantKey } from "./types";

export function Title({ children, kicker }: { children: ReactNode; kicker?: ReactNode }) {
  return (
    <div className="title">
      {kicker ? <div className="kicker">{kicker}</div> : null}
      <h1>{children}</h1>
    </div>
  );
}

/** Six marks, one per variant: filled when its whole decision matches the examiner's. */
export function Marks({ right, active }: { right: Record<VariantKey, boolean>; active?: VariantKey }) {
  return (
    <span className="marks" aria-label={`${KEYS.filter((k) => right[k]).length} of 6 versions match the examiner`}>
      {KEYS.map((k) => (
        <span
          key={k}
          className={`mark ${right[k] ? "hit" : ""} ${active === k ? "cur" : ""}`}
          title={`${k} · ${VARIANTS.find((v) => v.key === k)!.name}: ${right[k] ? "matches" : "differs"}`}
        >
          {k}
        </span>
      ))}
    </span>
  );
}

export function ClaimRow({ item }: { item: IndexItem }) {
  return (
    <div className="row-wrap">
      <a className="row" href={`#/claims/${item.id}`}>
        <span className="row-no">
          <b>Claim {item.number}</b>
          <span>
            {item.split} · {item.year}
          </span>
        </span>
        <span className="row-text">{item.preview.replace(/^\d+\s*\.\s*/, "")}</span>
        <span className="row-decision">
          <span className="label">Examiner</span>
          {decisionLabel(item.decision)}
          <em>{item.decision.map((d) => STATUTES[d]?.word).join(" + ")}</em>
        </span>
        <Marks right={item.right} />
        <span className="row-go" aria-hidden="true">
          →
        </span>
      </a>
    </div>
  );
}

export function Toggle<T extends string>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: readonly (readonly [T, string])[];
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div className="toggle" role="group" aria-label={label}>
      <span className="label">{label}</span>
      <div className="toggle-opts">
        {options.map(([v, text]) => (
          <button key={v} className={v === value ? "on" : ""} onClick={() => onChange(v)} aria-pressed={v === value}>
            {text}
          </button>
        ))}
      </div>
    </div>
  );
}

export const Loading = () => <div className="loading">Loading</div>;
