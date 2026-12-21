export type VariantKey = "A" | "B" | "C" | "D" | "E" | "F";

export interface IndexItem {
  id: string;
  split: "Test" | "OOD";
  application: string;
  art_unit: string;
  year: string;
  number: number;
  preview: string;
  decision: string[];
  right: Record<VariantKey, boolean>;
  documents: number;
  passages: number;
}

export interface Passage {
  passage_id: string;
  locator: string;
  text: string;
}

export interface PriorArt {
  document_id: string;
  kind: string;
  title: string;
  passages: Passage[];
}

export interface Ground {
  statute: string;
  references: string[];
}

export interface Cite {
  id: string;
  status: "ok" | "weak" | "wrong_document" | "missing";
}

export interface Mapping {
  limitation: string;
  disclosed: boolean;
  document_id: string | null;
  document_known: boolean;
  passages: Cite[];
}

export interface Output {
  grounds: Ground[];
  mapping: Mapping[];
  explanation: string | null;
  evidence_status: string | null;
}

export interface VariantResult {
  output: Output | null;
  decision: string[] | null;
  right: boolean;
  seconds: number | null;
  completion_tokens: number;
}

export interface Claim {
  id: string;
  split: "Test" | "OOD";
  application: string;
  art_unit: string;
  mail_date: string;
  claim: { number: number; text: string };
  limitations: string[];
  parent_claims: { number: number; text: string }[];
  prior_art: PriorArt[];
  examiner: {
    decision: string[];
    grounds: Ground[];
    mapping: { limitation: string; disclosed: boolean; document_id: string | null; passage_ids: string[] }[];
    text: string;
    text_cut: boolean;
    source: string;
  };
  variants: Record<VariantKey, VariantResult>;
}

export type Stat = [number | null, number, number];

export interface VariantStats {
  macro_f1: Stat;
  exact_match: Stat;
  false_rejection_rate: Stat;
  false_allowance_rate: Stat;
  citation_precision: Stat;
  unsupported_assertion_rate: Stat;
  f1: Record<string, Stat>;
  support: Record<string, number>;
  prompt_tokens_per_claim: number;
  completion_tokens_per_claim: number;
}

export interface Results {
  benchmark: Record<
    "Test" | "OOD",
    {
      examples: number;
      applications: number;
      variants: Record<VariantKey, VariantStats>;
      agreement: { variants_right: Record<string, number>; any_right: number; all_right: number };
    }
  >;
  evidence: Record<"base" | "sft" | "dpo", Record<string, Stat>>;
  latency: Record<string, { one_at_a_time: { seconds_p50: number }; "64_at_a_time": { claims_per_minute: number } }>;
}
