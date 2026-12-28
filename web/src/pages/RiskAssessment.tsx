// Risk assessment page for the bank teller
// The online account-opening system calls the same POST /predict directly, without this page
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
      message.success("Loaded an application from the test months 6-7");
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
      setResult(await predict("Branch", features));
      setRefreshKey((k) => k + 1); // refresh the records below
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <Typography.Title level={3}>Risk Assessment</Typography.Title>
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
