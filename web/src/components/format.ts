import type { RiskLevel } from "../api/types";

export const pct = (v: number | null | undefined, digits = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : `${(v * 100).toFixed(digits)}%`;

export const num = (v: number | null | undefined, digits = 4) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(digits);

export const RISK_COLORS: Record<RiskLevel, string> = {
  Low: "green",
  Medium: "orange",
  High: "red",
};

/** Full recommendation text shown on the page */
export const DECISION_TEXT: Record<string, string> = {
  Approve: "Approve",
  "Manual review": "Send to manual review",
  "Decline for now": "Decline for now, and send to manual confirmation",
};
