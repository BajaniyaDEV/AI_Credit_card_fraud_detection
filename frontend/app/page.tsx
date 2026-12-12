"use client";

import { useEffect, useMemo, useState } from "react";

const apiUrl = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const fields = ["Time", ...Array.from({ length: 28 }, (_, index) => `V${index + 1}`), "Amount"];
const emptyTransaction = Object.fromEntries(fields.map((field) => [field, 0]));
const tabs = ["Overview", "Transactions", "Review queue", "Model health"] as const;
type Tab = (typeof tabs)[number] | "Score transaction";

type Signal = {
  prediction_id: number;
  transaction_id: string;
  prediction: string;
  fraud_probability: number;
  threshold: number;
  risk_level: string;
  model_name: string;
  model_version: string;
  created_at: string;
  review_status?: string | null;
  queue_status?: string | null;
  queue_rank?: number;
  transaction?: Record<string, number>;
};

type ReviewQueueData = {
  date: string;
  timezone: string;
  capacity: number;
  total_alerts: number;
  in_queue: number;
  overflow: number;
  used: number;
  remaining: number;
  threshold: number;
  in_queue_items: Signal[];
  overflow_items: Signal[];
};

type ModelInfo = {
  model_name: string;
  model_version: string;
  strategy: string;
  threshold: number;
  supported_features: string[];
};

type Metrics = { active_model: Record<string, number | string>; comparison: Record<string, number | string>[] };
type Prediction = Signal;
type DatasetSample = Record<string, number | boolean | string>;
type Explanation = { positive_fraud_contributors: { feature: string; shap_contribution: number; direction: string }[]; negative_legitimate_contributors: { feature: string; shap_contribution: number; direction: string }[]; base_value: number };
type ThresholdRow = { threshold: number; Precision: number; Recall: number; F1: number; "False Positives": number; "False Negatives": number };

function formatPercent(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

function riskClass(level: string) {
  return level.toLowerCase();
}

function shortModel(name: string) {
  return name.replace("__class_weight", "").replaceAll("_", " ");
}

function formatAmount(signal: Signal) {
  const amount = signal.transaction?.Amount;
  return typeof amount === "number" ? new Intl.NumberFormat(undefined, { style: "currency", currency: "USD" }).format(amount) : "—";
}

function riskScore(signal: Signal) {
  return Math.round(signal.fraud_probability * 100);
}

function samplePayload(sample: DatasetSample) {
  return JSON.stringify(Object.fromEntries(fields.map((field) => [field, sample[field] ?? 0])), null, 2);
}

function StatCard({ label, value, note, tone = "neutral" }: { label: string; value: string | number; note: string; tone?: string }) {
  return <article className="stat-card"><div className={`stat-icon ${tone}`}>{tone === "danger" ? "!" : tone === "violet" ? "⌁" : tone === "teal" ? "◫" : "▣"}</div><span className="stat-label">{label}</span><strong>{value}</strong><small>{note}</small></article>;
}

function SignalTable({ signals, onSelect }: { signals: Signal[]; onSelect?: (signal: Signal) => void }) {
  if (!signals.length) return <div className="empty-table"><span>◌</span><strong>No prediction history yet.</strong><small>Score a transaction to create the first signal.</small></div>;
  return <div className="table-scroll"><table><thead><tr><th>Transaction</th><th>Decision</th><th>Probability</th><th>Risk</th><th>Model</th><th>Time</th><th>Status</th></tr></thead><tbody>{signals.map((signal) => <tr key={`${signal.prediction_id}-${signal.created_at}`} onClick={() => onSelect?.(signal)}><td><strong className="transaction-id">{signal.transaction_id}</strong><small>#{signal.prediction_id}</small></td><td><span className={`decision-badge ${signal.prediction === "FRAUD" ? "fraud" : "legitimate"}`}><i />{signal.prediction}</span></td><td className="probability-cell">{formatPercent(signal.fraud_probability)}</td><td><span className={`risk-pill ${riskClass(signal.risk_level)}`}>{signal.risk_level}</span></td><td>{shortModel(signal.model_name)}</td><td>{new Date(signal.created_at).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })}</td><td><span className="status-text">{signal.review_status ?? (signal.prediction === "FRAUD" ? "NEW" : "Not required")}</span></td></tr>)}</tbody></table></div>;
}

export default function Home() {
  const [activeTab, setActiveTab] = useState<Tab>("Overview");
  const [signals, setSignals] = useState<Signal[]>([]);
  const [queue, setQueue] = useState<ReviewQueueData | null>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [thresholdRows, setThresholdRows] = useState<ThresholdRow[]>([]);
  const [samples, setSamples] = useState<{ legitimate: DatasetSample; fraud: DatasetSample } | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [explanation, setExplanation] = useState<Explanation | null>(null);
  const [payload, setPayload] = useState(JSON.stringify(emptyTransaction, null, 2));
  const [apiHealthy, setApiHealthy] = useState<boolean | null>(null);
  const [loading, setLoading] = useState(true);
  const [scoring, setScoring] = useState(false);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [batchStatus, setBatchStatus] = useState("");

  async function loadDashboard() {
    setLoading(true);
    try {
      const [healthResponse, signalResponse, modelResponse, metricsResponse, samplesResponse, thresholdResponse, queueResponse] = await Promise.all([
        fetch(`${apiUrl}/health`), fetch(`${apiUrl}/signals?limit=100`), fetch(`${apiUrl}/model`), fetch(`${apiUrl}/metrics`), fetch(`${apiUrl}/samples`), fetch(`${apiUrl}/threshold-analysis`), fetch(`${apiUrl}/review-queue`),
      ]);
      if (healthResponse.ok) {
        const health = await healthResponse.json();
        setApiHealthy(health.model_available);
        // The API is up but has no model file yet: show its instructions instead of failing silently.
        if (!health.model_available && health.message) setError(health.message);
      } else setApiHealthy(false);
      if (signalResponse.ok) setSignals(await signalResponse.json());
      if (modelResponse.ok) setModel(await modelResponse.json());
      if (metricsResponse.ok) setMetrics(await metricsResponse.json());
      if (samplesResponse.ok) setSamples(await samplesResponse.json());
      if (thresholdResponse.ok) setThresholdRows((await thresholdResponse.json()).rows);
      if (queueResponse.ok) setQueue(await queueResponse.json());
    } catch {
      setApiHealthy(false);
      setError("The dashboard could not connect to the inference service.");
    } finally { setLoading(false); }
  }

  function exportSignals() {
    const header = "transaction_id,prediction,fraud_probability,risk_level,threshold,model,created_at,review_status";
    const rows = signals.map((signal) => [signal.transaction_id, signal.prediction, signal.fraud_probability, signal.risk_level, signal.threshold, signal.model_name, signal.created_at, signal.review_status ?? "NEW"].join(","));
    const blob = new Blob([[header, ...rows].join("\n")], { type: "text/csv" });
    const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = "fraudsignal-predictions.csv"; link.click(); URL.revokeObjectURL(link.href);
  }

  useEffect(() => { loadDashboard(); }, []);

  async function scoreTransaction() {
    setScoring(true); setError("");
    try {
      const response = await fetch(`${apiUrl}/predict`, { method: "POST", headers: { "Content-Type": "application/json" }, body: payload });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "The API rejected this transaction.");
      const normalizedPrediction = { ...body, created_at: body.created_at ?? body.timestamp ?? new Date().toISOString() };
      setPrediction(normalizedPrediction); setExplanation(null); await loadDashboard();
    } catch (requestError) { setError(requestError instanceof Error ? requestError.message : "Unable to reach the API."); }
    finally { setScoring(false); }
  }

  async function explainPrediction() {
    setError("");
    try {
      const response = await fetch(`${apiUrl}/explain`, { method: "POST", headers: { "Content-Type": "application/json" }, body: payload });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "The explanation service rejected this transaction.");
      setExplanation(body);
    } catch (requestError) { setError(requestError instanceof Error ? requestError.message : "Unable to generate explanation."); }
  }

  async function updateReview(signal: Signal, status: string) {
    try {
      const response = await fetch(`${apiUrl}/signals/${signal.prediction_id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ status }) });
      if (!response.ok) throw new Error("Review update failed");
      await loadDashboard();
    } catch (requestError) { setError(requestError instanceof Error ? requestError.message : "Review update failed."); }
  }

  async function uploadBatch(file: File) {
    setError(""); setBatchStatus("Scoring batch...");
    try {
      const form = new FormData(); form.append("file", file);
      const response = await fetch(`${apiUrl}/predict/batch/jobs`, { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? "Batch upload failed.");
      const jobId = body.job_id as string;
      let status = body;
      while (status.status === "queued" || status.status === "processing") {
        await new Promise((resolve) => setTimeout(resolve, 1000));
        const statusResponse = await fetch(`${apiUrl}/predict/batch/jobs/${jobId}`);
        status = await statusResponse.json();
        setBatchStatus(`Processing ${status.processed ?? 0} of ${status.total ?? 0} transactions...`);
      }
      if (status.status !== "completed") throw new Error(status.error ?? "Batch processing failed.");
      const downloadResponse = await fetch(`${apiUrl}${status.download_url}`);
      if (!downloadResponse.ok) throw new Error("Batch completed, but the result file could not be downloaded.");
      const resultBlob = await downloadResponse.blob();
      const link = document.createElement("a"); link.href = URL.createObjectURL(resultBlob); link.download = "fraudsignal-batch-results.csv"; link.style.display = "none"; document.body.appendChild(link); link.click(); setTimeout(() => { URL.revokeObjectURL(link.href); link.remove(); }, 1000);
      setBatchStatus(`${status.total} transactions scored. Results downloaded.`); await loadDashboard();
    } catch (requestError) { setBatchStatus(""); setError(requestError instanceof Error ? requestError.message : "Batch upload failed."); }
  }

  const fraudSignals = signals.filter((signal) => signal.prediction === "FRAUD");
  // Open alerts inside today's review capacity (the API ranks them by fraud probability).
  const reviewSignals = (queue?.in_queue_items ?? []).filter(isOpenAlert);
  const filteredSignals = useMemo(() => signals.filter((signal) => `${signal.transaction_id} ${signal.prediction} ${signal.risk_level}`.toLowerCase().includes(search.toLowerCase())), [signals, search]);
  const pageCopy: Record<Tab, [string, string]> = { Overview: ["Dashboard", "Fraud detection overview"], Transactions: ["Transactions", "Review every scored transaction"], "Review queue": ["Fraud alerts", "Investigate high-risk signals"], "Model health": ["Analytics", "Understand model performance"], "Score transaction": ["Transactions", "Score a new transaction"] };

  return <main className="app-shell">
    <aside className="sidebar"><div className="brand"><span className="brand-mark">FS</span><span>FraudSignal<small>Operations console</small></span></div><div className="nav-label">Workspace</div><nav aria-label="Main navigation">{tabs.map((tab, index) => <button key={tab} className={activeTab === tab ? "nav-item active" : "nav-item"} onClick={() => setActiveTab(tab)}><span className="nav-icon">{["⌂", "▤", "◉", "⌁"][index]}</span>{tab}{tab === "Review queue" && reviewSignals.length > 0 && <b>{reviewSignals.length}</b>}</button>)}</nav><div className="sidebar-footer"><div className="user-avatar">AM</div><div><strong>Analyst mode</strong><small>Local environment</small></div></div></aside>
    <section className="content"><header className="topbar"><div><p className="breadcrumb">Dashboard / {pageCopy[activeTab][0]}</p><h1>{pageCopy[activeTab][1]}</h1><p className="subheading">Real-time intelligence across scored transactions.</p></div><div className="top-actions"><span className={apiHealthy ? "connection online" : "connection"}><i />{apiHealthy === null ? "Checking service" : apiHealthy ? "Live monitoring" : "Model or API unavailable"}</span><button className="outline-button" onClick={exportSignals}>Export report ↗</button><div className="profile">A</div></div></header>
      {error && <div className="alert-banner">{error}<button onClick={() => setError("")}>Dismiss</button></div>}
      {activeTab === "Overview" && <Overview signals={signals} fraudSignals={fraudSignals} reviewSignals={reviewSignals} model={model} onSelect={(signal) => { setPrediction(signal); setActiveTab("Score transaction"); }} />}
      {activeTab === "Transactions" && <Transactions signals={filteredSignals} search={search} setSearch={setSearch} batchStatus={batchStatus} onBatch={uploadBatch} onSelect={(signal) => { setPrediction(signal); setActiveTab("Score transaction"); }} onNew={() => setActiveTab("Score transaction")} />}
      {activeTab === "Review queue" && <ReviewQueue queue={queue} onReview={updateReview} onSelect={(signal) => { setPrediction(signal); setActiveTab("Score transaction"); }} />}
      {activeTab === "Model health" && <ModelHealth model={model} metrics={metrics} thresholdRows={thresholdRows} loading={loading} />}
      {activeTab === "Score transaction" && <ScoreTransaction payload={payload} setPayload={setPayload} prediction={prediction} explanation={explanation} model={model} samples={samples} scoring={scoring} error={error} onScore={scoreTransaction} onExplain={explainPrediction} onReset={() => setPayload(JSON.stringify(emptyTransaction, null, 2))} />}
      <footer className="footer"><span>FraudSignal / Academic demonstration</span><span>Model decisions support review; they do not replace analyst judgment.</span></footer>
    </section>
  </main>;
}

function Overview({ signals, fraudSignals, reviewSignals, model, onSelect }: { signals: Signal[]; fraudSignals: Signal[]; reviewSignals: Signal[]; model: ModelInfo | null; onSelect: (signal: Signal) => void }) {
  const averageProbability = signals.length ? signals.reduce((sum, signal) => sum + signal.fraud_probability, 0) / signals.length : 0;
  return <><div className="stats-grid"><StatCard label="Transactions scored" value={signals.length} note="Persisted local signals" tone="neutral" /><StatCard label="Fraud signals" value={fraudSignals.length} note="Actual model decisions" tone="danger" /><StatCard label="Review queue" value={reviewSignals.length} note="New or under review" tone="teal" /><StatCard label="Active model" value={model?.model_name ?? "Loading"} note={model ? `${model.strategy} · ${model.model_version}` : "Reading metadata"} tone="violet" /></div><div className="overview-grid"><section className="panel chart-panel"><div className="panel-title"><div><h2>Transaction activity</h2><p>Recorded prediction volume and detected fraud.</p></div><span className="live-pill"><i />Live</span></div>{signals.length ? <div className="activity-bars">{signals.slice(0, 12).reverse().map((signal) => <div className="activity-bar" key={signal.prediction_id}><span style={{ height: `${Math.max(12, signal.fraud_probability * 100)}%` }} className={signal.prediction === "FRAUD" ? "fraud-bar" : "safe-bar"} /><small>{new Date(signal.created_at).toLocaleDateString([], { weekday: "short" })}</small></div>)}</div> : <div className="chart-empty">No prediction history yet. The activity chart will populate after scoring.</div>}<div className="legend"><span><i className="safe-dot" />Legitimate</span><span><i className="fraud-dot" />Fraud detected</span></div></section><section className="panel distribution-panel"><div className="panel-title"><div><h2>Risk distribution</h2><p>Current local signal set.</p></div></div><div className="distribution-ring" style={{ background: `conic-gradient(#ef7665 ${fraudSignals.length / Math.max(1, signals.length) * 100}%, #9cdb75 0)` }}><div><strong>{signals.length}</strong><small>analysed</small></div></div><div className="distribution-list"><span><i className="safe-dot" />Legitimate <b>{signals.length - fraudSignals.length}</b></span><span><i className="medium-dot" />Average probability <b>{formatPercent(averageProbability)}</b></span><span><i className="fraud-dot" />Fraud <b>{fraudSignals.length}</b></span></div></section></div><section className="panel table-panel"><div className="panel-title"><div><h2>Recent transactions</h2><p>Latest signals from the local prediction store.</p></div><button className="outline-button" onClick={() => onSelect(signals[0])} disabled={!signals.length}>Open latest →</button></div><SignalTable signals={signals.slice(0, 6)} onSelect={onSelect} /></section></>;
}

function Transactions({ signals, search, setSearch, batchStatus, onBatch, onSelect, onNew }: { signals: Signal[]; search: string; setSearch: (value: string) => void; batchStatus: string; onBatch: (file: File) => void; onSelect: (signal: Signal) => void; onNew: () => void }) {
  const average = signals.length ? signals.reduce((sum, signal) => sum + signal.fraud_probability, 0) / signals.length : 0;
  const [riskFilter, setRiskFilter] = useState("All");
  const visibleSignals = riskFilter === "All" ? signals : signals.filter((signal) => signal.risk_level.toLowerCase() === riskFilter.toLowerCase());
  const highCount = signals.filter((signal) => signal.risk_level === "HIGH").length;
  const mediumCount = signals.filter((signal) => signal.risk_level === "MEDIUM").length;
  const safeCount = signals.filter((signal) => signal.risk_level === "LOW").length;
  return <><section className="transaction-summary"><div><span className="eyebrow">TRANSACTION MONITOR</span><h2>Recent transactions</h2><p>{signals.length} locally scored payment records · Risk scores range from 0 to 100</p></div><div className="transaction-summary-actions"><button className="primary-small" onClick={onNew}>+ Score transaction</button><label className="upload-button">Upload CSV<input type="file" accept=".csv,text/csv" onChange={(event) => { const file = event.target.files?.[0]; if (file) onBatch(file); event.currentTarget.value = ""; }} /></label></div></section><section className="panel table-panel large-table transaction-table-panel"><div className="transaction-toolbar"><label className="search-box transaction-search">⌕<input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search transaction" /></label><div className="risk-filter" role="tablist" aria-label="Filter transactions by risk">{[["All", signals.length], ["High", highCount], ["Medium", mediumCount], ["Safe", safeCount]].map(([label, count]) => <button key={label} className={riskFilter === label ? "active" : ""} onClick={() => setRiskFilter(String(label))} role="tab" aria-selected={riskFilter === label}>{label}<span>{count}</span></button>)}</div></div>{batchStatus && <p className="batch-status">{batchStatus}</p>}<div className="table-scroll transaction-table-scroll"><table className="transaction-table"><thead><tr><th>Transaction</th><th>Decision</th><th>Amount</th><th>Risk score</th><th>Model</th><th>Status</th><th aria-label="Actions" /></tr></thead><tbody>{visibleSignals.length ? visibleSignals.map((signal) => <tr key={`${signal.prediction_id}-${signal.created_at}`} onClick={() => onSelect(signal)}><td><strong className="transaction-id">{signal.transaction_id}</strong><small>{new Date(signal.created_at).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })} · #{signal.prediction_id}</small></td><td><span className={`decision-badge ${signal.prediction === "FRAUD" ? "fraud" : "legitimate"}`}><i />{signal.prediction === "FRAUD" ? "Review" : "Legitimate"}</span></td><td className="amount-cell">{formatAmount(signal)}</td><td><div className="score-cell"><span className={`score-track ${riskClass(signal.risk_level)}`}><i style={{ width: `${Math.max(4, riskScore(signal))}%` }} /></span><strong>{riskScore(signal)}</strong></div></td><td><span className="model-cell">{shortModel(signal.model_name)}</span><small className="model-version">{signal.model_version}</small></td><td><span className={`status-chip ${riskClass(signal.risk_level)}`}><i />{signal.risk_level === "LOW" ? "Safe" : signal.review_status?.replaceAll("_", " ") ?? "New"}</span></td><td><button className="row-action" aria-label={`Open ${signal.transaction_id}`} onClick={(event) => { event.stopPropagation(); onSelect(signal); }}>•••</button></td></tr>) : <tr><td colSpan={7}><div className="empty-table"><span>◌</span><strong>No matching transactions.</strong><small>Try another search or risk filter.</small></div></td></tr>}</tbody></table></div></section></>;
}

function isOpenAlert(signal: Signal) {
  return ["NEW", "UNDER_REVIEW"].includes(signal.review_status ?? "NEW");
}

function byScore(first: Signal, second: Signal) {
  return second.fraud_probability - first.fraud_probability;
}

function QueueCard({ signal, overflow, onReview, onSelect }: { signal: Signal; overflow: boolean; onReview: (signal: Signal, status: string) => void; onSelect: (signal: Signal) => void }) {
  return <article className={overflow ? "queue-item overflow-item" : "queue-item"}><div className={`queue-icon ${riskClass(signal.risk_level)}`}>{overflow ? "…" : "!"}</div><div className="queue-copy"><div><strong>{signal.transaction_id}</strong><span className={`risk-pill ${riskClass(signal.risk_level)}`}>{signal.risk_level}</span><span className={`queue-tag ${overflow ? "overflow" : "in-queue"}`}>{overflow ? "Overflow" : `In queue #${signal.queue_rank ?? "—"}`}</span></div><p>{formatPercent(signal.fraud_probability)} fraud probability · threshold {formatPercent(signal.threshold)}</p><small>{new Date(signal.created_at).toLocaleString()} · {shortModel(signal.model_name)} · {(signal.review_status ?? "NEW").replaceAll("_", " ")}</small><div className="queue-actions"><button className="primary-small" onClick={() => onSelect(signal)}>Investigate</button>{isOpenAlert(signal) && <button className="secondary-small" onClick={() => onReview(signal, "DISMISSED")}>Dismiss</button>}</div></div><strong className="queue-score">{formatPercent(signal.fraud_probability)}</strong></article>;
}

function ReviewQueue({ queue, onReview, onSelect }: { queue: ReviewQueueData | null; onReview: (signal: Signal, status: string) => void; onSelect: (signal: Signal) => void }) {
  const inQueue = (queue?.in_queue_items ?? []).filter(isOpenAlert).sort(byScore);
  const overflow = [...(queue?.overflow_items ?? [])].sort(byScore);
  const capacity = queue?.capacity ?? 0;
  const used = queue?.used ?? 0;
  const usedLabel = queue ? `${used} of ${capacity} used today` : "Loading review capacity";
  return <><div className="stats-grid four"><StatCard label="Daily capacity" value={queue ? `${used} / ${capacity}` : "—"} note={queue ? `${usedLabel} (${queue.date}, UTC)` : usedLabel} tone="teal" /><StatCard label="Open in queue" value={inQueue.length} note="New or under review" tone="danger" /><StatCard label="Overflow" value={queue?.overflow ?? 0} note={queue?.overflow ? "Over capacity: not reviewed today" : "No overflow today"} tone="violet" /><StatCard label="Alerts today" value={queue?.total_alerts ?? 0} note={queue ? `Score at or above ${formatPercent(queue.threshold)}` : "—"} tone="neutral" /></div><div className="capacity-meter" role="meter" aria-label="Daily review capacity used" aria-valuemin={0} aria-valuemax={capacity} aria-valuenow={used}><i style={{ width: `${capacity ? Math.min(100, (used / capacity) * 100) : 0}%` }} /><span>{usedLabel}</span></div><div className="review-layout"><section className="panel queue-panel"><div className="panel-title"><div><h2>Priority queue</h2><p>Highest fraud probability first, up to the daily capacity.</p></div><span className="count-badge">{inQueue.length} open</span></div>{inQueue.length ? inQueue.map((signal) => <QueueCard key={signal.prediction_id} signal={signal} overflow={false} onReview={onReview} onSelect={onSelect} />) : <div className="queue-empty"><span>✓</span><strong>Review queue is clear.</strong><small>Fraud alerts within today's capacity will appear here, highest score first.</small></div>}</section><aside className="insight-panel"><span className="eyebrow">DAILY CAPACITY</span><h2>Review the highest scores first.</h2><p>Every transaction at or above the {queue ? formatPercent(queue.threshold) : "locked"} threshold is flagged. When a day has more than {capacity || "the capacity of"} alerts, the highest scores stay in the queue and the rest wait in overflow. The threshold and the decisions never change.</p><div className="insight-bars"><i /><i /><i /><i /><i /></div><span className="insight-caption">Project-defined workflow · UTC calendar day</span></aside></div><section className="panel queue-panel overflow-panel"><div className="panel-title"><div><h2>Overflow</h2><p>Alerts beyond today's capacity, highest score first. They are still fraud alerts.</p></div><span className="count-badge">{overflow.length}</span></div>{overflow.length ? overflow.map((signal) => <QueueCard key={signal.prediction_id} signal={signal} overflow onReview={onReview} onSelect={onSelect} />) : <div className="queue-empty"><span>✓</span><strong>No overflow.</strong><small>Today's alerts fit within the review capacity.</small></div>}</section></>;
}

function ModelHealth({ model, metrics, thresholdRows, loading }: { model: ModelInfo | null; metrics: Metrics | null; thresholdRows: ThresholdRow[]; loading: boolean }) {
  const active = metrics?.active_model ?? {};
  const metricRows = ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"];
  return <><div className="stats-grid three"><StatCard label="Precision" value={active.Precision !== undefined ? formatPercent(Number(active.Precision)) : "—"} note="Validation result (threshold 0.5)" tone="teal" /><StatCard label="Recall" value={active.Recall !== undefined ? formatPercent(Number(active.Recall)) : "—"} note="Validation result (threshold 0.5)" tone="violet" /><StatCard label="PR-AUC" value={active["PR-AUC"] !== undefined ? formatPercent(Number(active["PR-AUC"])) : "—"} note="Imbalanced-data measure" tone="neutral" /></div><div className="health-grid"><section className="panel health-card"><div className="panel-title"><div><h2>Active model</h2><p>Loaded by the FastAPI inference service.</p></div><span className="live-pill"><i />{loading ? "Loading" : "Active"}</span></div><div className="model-summary"><strong>{model?.model_name ?? "Unavailable"}</strong><span>{model?.strategy ?? "—"} · {model?.model_version ?? "—"}</span><small>Classification threshold: {model ? formatPercent(model.threshold) : "—"}</small></div><div className="confusion-grid"><div><span>False positives</span><strong>{active["False Positives"] ?? "—"}</strong></div><div><span>False negatives</span><strong>{active["False Negatives"] ?? "—"}</strong></div><div><span>True positives</span><strong>{active["True Positives"] ?? "—"}</strong></div><div><span>True negatives</span><strong>{active["True Negatives"] ?? "—"}</strong></div></div></section><section className="panel comparison-card"><div className="panel-title"><div><h2>Model comparison</h2><p>Validation results at threshold 0.5. The test split is reserved for the final comparison.</p></div></div>{metrics ? <div className="metric-table"><div className="metric-row metric-head"><span>Model</span>{metricRows.map((metric) => <span key={metric}>{metric}</span>)}</div>{metrics.comparison.map((row, index) => <div className="metric-row" key={`${row.Model}-${row.ImbalanceStrategy}-${index}`}><strong>{String(row.Model)}</strong>{metricRows.map((metric) => <span key={metric}>{formatPercent(Number(row[metric]))}</span>)}</div>)}</div> : <div className="chart-empty">Metrics are unavailable.</div>}</section></div><section className="panel threshold-panel"><div className="panel-title"><div><h2>Threshold what-if analysis</h2><p>Validation-only trade-off. This does not change the active threshold.</p></div><span className="record-tag">Simulation</span></div>{thresholdRows.length ? <div className="threshold-bars">{thresholdRows.filter((_, index) => index % 5 === 0).map((row) => <div className="threshold-row" key={row.threshold}><span>{formatPercent(row.threshold)}</span><div><i style={{ width: `${row.Precision * 100}%` }} /><b>Precision {formatPercent(row.Precision)}</b></div><div><i className="recall-bar" style={{ width: `${row.Recall * 100}%` }} /><b>Recall {formatPercent(row.Recall)}</b></div></div>)}</div> : <div className="chart-empty">Threshold analysis is unavailable.</div>}</section></>;
}

function ScoreTransaction({ payload, setPayload, prediction, explanation, model, samples, scoring, error, onScore, onExplain, onReset }: { payload: string; setPayload: (value: string) => void; prediction: Prediction | null; explanation: Explanation | null; model: ModelInfo | null; samples: { legitimate: DatasetSample; fraud: DatasetSample } | null; scoring: boolean; error: string; onScore: () => void; onExplain: () => void; onReset: () => void }) {
  return <div className="score-layout"><section className="panel score-panel"><div className="panel-title"><div><h2>Score a transaction</h2><p>Use the anonymized fields expected by the trained model.</p></div><span className="live-pill"><i />Live</span></div><div className="sample-actions"><span>Demo examples</span><button onClick={() => samples && setPayload(samplePayload(samples.legitimate))} disabled={!samples}>Load legitimate example</button><button onClick={() => samples && setPayload(samplePayload(samples.fraud))} disabled={!samples}>Load fraud example</button></div><div className="field-label"><span>Transaction payload</span><button className="text-button" onClick={onReset}>Reset sample</button></div><textarea value={payload} onChange={(event) => setPayload(event.target.value)} spellCheck={false} aria-label="Transaction JSON" /><div className="helper-row"><span>Required: Time, V1–V28, Amount</span><span>Class is never accepted as input</span></div><button className="primary-action" onClick={onScore} disabled={scoring}>{scoring ? "Running inference" : "Run fraud check"}<span>↗</span></button>{error && <p className="error">{error}</p>}</section><section className="panel decision-panel"><div className="panel-title"><div><h2>Latest decision</h2><p>Probability and classification stay separate.</p></div><span className="record-tag">{prediction ? prediction.transaction_id : "Awaiting input"}</span></div>{prediction ? <><div className={`decision-card ${prediction.prediction === "FRAUD" ? "fraud" : "clear"}`}><div className="decision-top"><span className="decision-dot" /><span>{prediction.prediction === "FRAUD" ? "Review required" : "No immediate flag"}</span></div><strong>{prediction.prediction}</strong><div className="score-ring"><span>{formatPercent(prediction.fraud_probability)}</span></div><div className="decision-meta"><div><span>Risk level</span><strong className={`risk-text ${riskClass(prediction.risk_level)}`}>{prediction.risk_level}</strong></div><div><span>Threshold</span><strong>{formatPercent(prediction.threshold)}</strong></div><div><span>Model</span><strong>{shortModel(prediction.model_name)}</strong></div><div><span>Timestamp</span><strong>{prediction.created_at ? new Date(prediction.created_at).toLocaleTimeString() : "Just now"}</strong></div></div></div><button className="explain-button" onClick={onExplain}>Why did the model decide this? ↗</button>{explanation && <div className="explanation-box"><strong>Model attribution</strong><small>SHAP shows contribution, not causation.</small>{explanation.positive_fraud_contributors.slice(0, 3).map((item) => <div className="contributor fraud-contributor" key={`positive-${item.feature}`}><span>{item.feature}</span><b>+{item.shap_contribution.toFixed(3)}</b></div>)}{explanation.negative_legitimate_contributors.slice(0, 2).map((item) => <div className="contributor safe-contributor" key={`negative-${item.feature}`}><span>{item.feature}</span><b>{item.shap_contribution.toFixed(3)}</b></div>)}</div>}</> : <div className="empty-state"><div className="empty-icon">↗</div><strong>Ready for a signal</strong><span>Submit a transaction to see the model decision and risk context.</span></div>}</section></div>;
}
