import { useEffect, useState, useSyncExternalStore } from "react";
import type { Claim, IndexItem, Results, VariantKey } from "./types";

export const VARIANTS: { key: VariantKey; name: string; kind: string; plain: string; weights: string; prompt: string }[] = [
  { key: "A", name: "Zero-shot", kind: "Instructions only",
    plain: "The model as downloaded, given one written instruction.",
    weights: "Qwen3-8B, frozen", prompt: "One fixed prompt" },
  { key: "B", name: "Few-shot", kind: "Instructions only",
    plain: "The same model and instruction, plus five worked examples.",
    weights: "Qwen3-8B, frozen", prompt: "Five handcrafted demonstrations" },
  { key: "C", name: "Pipeline + GEPA", kind: "Instructions rewritten automatically",
    plain: "The same model. The task is split into three steps, and a search (GEPA) rewrites the instructions.",
    weights: "Qwen3-8B, frozen", prompt: "Three stages, instructions found by GEPA" },
  { key: "D", name: "QLoRA SFT", kind: "Trained on examples",
    plain: "The model trained further on 20,851 claims that examiners had already decided.",
    weights: "Fine-tuned on 20,851 claims", prompt: "The zero-shot prompt" },
  { key: "E", name: "SFT + DPO", kind: "Trained on examples",
    plain: "D, trained again on 4,052 pairs of a better and a worse answer.",
    weights: "Fine-tuned, then 4,052 preference pairs", prompt: "The zero-shot prompt" },
  { key: "F", name: "Hybrid", kind: "Trained, then instructions rewritten",
    plain: "E with the automatic rewriting on top. The search kept E's instruction, so F answers almost exactly as E does.",
    weights: "The SFT + DPO adapter", prompt: "GEPA on its prompt, which kept it" },
];
export const KEYS = VARIANTS.map((v) => v.key);

export const STATUTES: Record<string, { short: string; word: string; long: string }> = {
  no_rejection: { short: "Allowable", word: "Allowed", long: "The earlier documents do not show this claim" },
  "102": { short: "§102", word: "Not new", long: "Not new: one earlier document already describes all of it" },
  "103": { short: "§103", word: "Obvious", long: "Obvious: earlier documents, combined, make it obvious" },
  "112": { short: "§112", word: "Unclear", long: "Unclear: the wording is indefinite, or the application does not back it" },
  "101": { short: "§101", word: "Not eligible", long: "Not eligible: an abstract idea or another thing that cannot be patented" },
};
export const CLASSES = ["no_rejection", "102", "103", "112", "101"];

export const decisionLabel = (d: string[] | null) =>
  d === null ? "Unreadable" : d.map((s) => STATUTES[s]?.short ?? s).join(" + ");

export function documentLabel(id: string): string {
  if (/^\d{11}$/.test(id)) return `US ${id.slice(0, 4)}/${id.slice(4)}`;
  if (/^\d+$/.test(id)) return `US ${Number(id).toLocaleString("en-US")}`;
  return id.replace(/^([A-Z]{2})(\d)/, "$1 $2");
}

export const pct = (x: number | null, digits = 0) => (x === null ? "–" : `${(100 * x).toFixed(digits)}%`);
export const f3 = (x: number | null) => (x === null ? "–" : x.toFixed(3));

// ---------------------------------------------------------------- data

const cache = new Map<string, Promise<unknown>>();
function load<T>(path: string): Promise<T> {
  if (!cache.has(path))
    cache.set(
      path,
      fetch(`./data/${path}`).then((r) => {
        if (!r.ok) throw new Error(`${path}: ${r.status}`);
        return r.json();
      }),
    );
  return cache.get(path) as Promise<T>;
}

function useData<T>(path: string | null): T | null {
  const [state, setState] = useState<{ path: string; data: T } | null>(null);
  useEffect(() => {
    if (!path) return;
    let live = true;
    load<T>(path).then((data) => live && setState({ path, data }));
    return () => {
      live = false;
    };
  }, [path]);
  return state && state.path === path ? state.data : null;
}

export const useIndex = () => useData<IndexItem[]>("index.json");
export const useResults = () => useData<Results>("results.json");
export const useClaim = (id: string | null) => useData<Claim>(id ? `claims/${id}.json` : null);

// ---------------------------------------------------------------- routes

function subscribeHash(cb: () => void) {
  window.addEventListener("hashchange", cb);
  return () => window.removeEventListener("hashchange", cb);
}
export function useRoute(): string[] {
  const hash = useSyncExternalStore(subscribeHash, () => window.location.hash);
  return hash.replace(/^#\/?/, "").split("?")[0].split("/").filter(Boolean);
}
/** Parameters after "?" in the hash, e.g. #/claims/<id>?v=D&l=2. */
export const hashQuery = () => new URLSearchParams(window.location.hash.split("?")[1] ?? "");
export const go = (path: string) => {
  window.location.hash = path;
};

// ---------------------------------------------------------------- text

const STOP = new Set(
  "the and for that this with from said wherein which are was were has have had being been into onto each such than then them they their there here when where what while more least one two first second third also other any all not can may its per via about between over under upon within without comprising comprises comprise including includes according claim claims further having".split(
    " ",
  ),
);
export function contentWords(text: string): Set<string> {
  const out = new Set<string>();
  for (const w of text.toLowerCase().match(/[a-z][a-z-]{2,}/g) ?? []) if (!STOP.has(w)) out.add(stem(w));
  return out;
}
const stem = (w: string) => w.replace(/(ing|ed|es|s)$/, "");

/** The passage split into runs, flagged where a word is shared with the limitation. */
export function sharedRuns(text: string, words: Set<string>): { text: string; hit: boolean }[] {
  if (!words.size) return [{ text, hit: false }];
  const runs: { text: string; hit: boolean }[] = [];
  let last = 0;
  for (const m of text.matchAll(/[A-Za-z][A-Za-z-]{2,}/g)) {
    const w = m[0].toLowerCase();
    if (STOP.has(w) || !words.has(stem(w))) continue;
    if (m.index! > last) runs.push({ text: text.slice(last, m.index), hit: false });
    runs.push({ text: m[0], hit: true });
    last = m.index! + m[0].length;
  }
  if (last < text.length) runs.push({ text: text.slice(last), hit: false });
  return runs;
}
