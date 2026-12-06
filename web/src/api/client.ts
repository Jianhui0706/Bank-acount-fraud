// 调后端的函数。所有请求都走 /api 前缀：
// 本机开发时由 Vite 转给 localhost:8000，Docker 里由 nginx 转给 api 容器。

import type {
  ApplicationFeatures,
  Channel,
  ModelInfo,
  PredictionRecord,
  PredictResponse,
  RiskLevel,
} from "./types";

const BASE = "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      // 不是 JSON，就用状态码
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export function getModelInfo(): Promise<ModelInfo> {
  return request<ModelInfo>("/model/info");
}

export function getSample(): Promise<{ features: ApplicationFeatures }> {
  return request("/sample");
}

export function predict(channel: Channel, features: ApplicationFeatures): Promise<PredictResponse> {
  return request<PredictResponse>("/predict", {
    method: "POST",
    body: JSON.stringify({ channel, features }),
  });
}

export interface PredictionFilters {
  limit?: number;
  risk_level?: RiskLevel;
  date_from?: string; // YYYY-MM-DD
  date_to?: string;
}

export function getPredictions(filters: PredictionFilters = {}): Promise<PredictionRecord[]> {
  const params = new URLSearchParams();
  Object.entries(filters).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") params.set(key, String(value));
  });
  const query = params.toString();
  return request<PredictionRecord[]>(`/predictions${query ? `?${query}` : ""}`);
}
