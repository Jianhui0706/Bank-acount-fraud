import type { RiskLevel } from "../api/types";

export const pct = (v: number | null | undefined, digits = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : `${(v * 100).toFixed(digits)}%`;

export const num = (v: number | null | undefined, digits = 4) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(digits);

export const RISK_COLORS: Record<RiskLevel, string> = {
  低: "green",
  中: "orange",
  高: "red",
};

/** 页面上显示的开卡建议全文（1.3 的规则） */
export const DECISION_TEXT: Record<string, string> = {
  通过: "通过",
  转人工复核: "转人工复核",
  暂不通过: "暂不通过，并转人工确认",
};
