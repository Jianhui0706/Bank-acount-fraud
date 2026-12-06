// 顾客风险评估页：银行柜员用（用户故事 1、2、3）
// 线上开卡系统（用户故事 4）不经过页面，直接调用同一个 POST /predict 接口
import { useState } from "react";
import { Alert, App, Typography } from "antd";
import { getSample, predict } from "../api/client";
import type { ApplicationFeatures, PredictResponse } from "../api/types";
import ApplicationForm from "../components/ApplicationForm";
import RecentPredictionsTable from "../components/RecentPredictionsTable";
import RiskResultCard from "../components/RiskResultCard";

export default function RiskAssessment() {
  const { message } = App.useApp();
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loadingSample, setLoadingSample] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);

  const loadSample = async () => {
    setLoadingSample(true);
    setError(null);
    try {
      const { features } = await getSample();
      setResult(null);
      message.success("已载入一条 6–7 月测试数据里的申请");
      return features;
    } catch (e) {
      setError((e as Error).message);
      return null;
    } finally {
      setLoadingSample(false);
    }
  };

  const submit = async (features: ApplicationFeatures) => {
    setSubmitting(true);
    setError(null);
    try {
      setResult(await predict("柜台", features));
      setRefreshKey((k) => k + 1); // 刷新下方的评估记录
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <Typography.Title level={3}>顾客风险评估</Typography.Title>
      {error && <Alert type="error" showIcon closable title={error} style={{ marginBottom: 16 }} />}
      <ApplicationForm
        loadingSample={loadingSample}
        submitting={submitting}
        onLoadSample={loadSample}
        onSubmit={submit}
      />
      {result && <RiskResultCard result={result} />}
      <RecentPredictionsTable refreshKey={refreshKey} />
    </>
  );
}
