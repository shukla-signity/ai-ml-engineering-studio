"use client";

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Card, Notice, Select, Spinner, Stat, Table, Td } from "@/components/ui";
import { api, ApiError, ModelVersion } from "@/lib/api";
import { LOWER_IS_BETTER, num, pct } from "@/lib/format";

type Gate = { passed: boolean; checks: { status: string; reason: string }[] };
type Unc = { status?: string; reason?: string; coverage?: number; test_coverage?: number; brier_test_before?: number; brier_test_after?: number };
type CardResponse = {
  task: string;
  gate: Gate | null;
  uncertainty: Unc | null;
  card: {
    baseline: { metric: string; model: number | null; baseline: number | null };
    importances?: { features?: { feature: string; importance: number }[]; unit?: string; rows_used?: number; reason?: string };
    learning_curve?: { points?: { n_train: number; train_score: number; validation_score: number }[]; verdict?: string };
    weak_segments?: Record<string, unknown>[];
    limitations?: string[];
  };
};
type Experiment = {
  winner: string;
  candidates: { selected: boolean; gap?: number | null; cv_score?: number | null; train_score?: number | null }[];
  test_metrics: Record<string, unknown>;
  baseline_test_metrics: Record<string, unknown>;
  gate?: Gate;
};

const mark = { pass: "✅", warn: "⚠️", fail: "❌" } as Record<string, string>;
const COLORS = { a: "var(--color-brand)", b: "var(--color-warn)" };

export default function Performance({ versions }: { versions: ModelVersion[] }) {
  const [pick, setPick] = useState<string>("");
  const chosen = versions.find((v) => v.model_id === pick) ?? versions.find((v) => v.status === "production") ?? versions[0];
  const id = chosen.model_id;
  const card = useQuery({
    queryKey: ["card", id],
    queryFn: async () => {
      try { return await api<CardResponse>(`/models/${id}/card`); } catch (e) { if (e instanceof ApiError && e.status === 404) return null; throw e; }
    },
  });
  const exp = useQuery({
    queryKey: ["experiment", id],
    queryFn: async () => {
      try { return await api<Experiment>(`/models/${id}/experiment`); } catch (e) { if (e instanceof ApiError && e.status === 404) return null; throw e; }
    },
  });
  return (
    <div className="space-y-6">
      <div className="w-72">
        <Select aria-label="Version" value={id} onChange={(e) => setPick(e.target.value)}>
          {versions.map((v) => <option key={v.model_id} value={v.model_id}>v{v.version} · {v.status}</option>)}
        </Select>
      </div>
      {chosen.status !== "production" && <Notice tone="info">This is a {chosen.status} version, not the one serving your business.</Notice>}
      {card.isPending || exp.isPending ? <Spinner /> : card.data === null || card.data === undefined ? (
        <Notice tone="info">This model was trained before model cards existed. Train it again to see one.</Notice>
      ) : (
        <Body card={card.data} exp={exp.data ?? null} />
      )}
    </div>
  );
}

function Body({ card, exp }: { card: CardResponse; exp: Experiment | null }) {
  const c = card.card;
  const metric = c.baseline.metric;
  const lower = LOWER_IS_BETTER.has(metric);
  const gate = card.gate ?? exp?.gate ?? null;
  const win = exp?.candidates.find((k) => k.selected);
  const bigGap = win && win.gap != null && Math.abs(win.gap) > Math.max(0.1 * Math.abs(win.cv_score ?? 0), 0.05);
  const imp = c.importances;
  const points = c.learning_curve?.points ?? [];
  const metricRows = exp ? Object.keys(exp.test_metrics).filter((k) => typeof exp.test_metrics[k] === "number") : [];
  return (
    <>
      {gate && (gate.passed ? <Notice tone="ok">This model passed its promotion checks.</Notice> : <Notice>This model did not pass its promotion checks. Do not rely on it.</Notice>)}
      <section aria-labelledby="h-base">
        <h2 id="h-base" className="mb-3 text-sm font-semibold">Against a trivial guess</h2>
        <div className="grid gap-4 sm:grid-cols-3">
          <Stat label={`This model (${metric})`} value={num(c.baseline.model)} />
          <Stat label="Baseline (always guess the typical value)" value={num(c.baseline.baseline)} />
          <Stat label="Better is" value={lower ? "lower" : "higher"} />
        </div>
        {gate && <ul className="mt-3 space-y-1 text-sm">{gate.checks.map((k, i) => <li key={i}>{mark[k.status] ?? "•"} {k.reason}</li>)}</ul>}
        {exp && metricRows.length > 0 && (
          <details className="mt-3 text-sm"><summary className="cursor-pointer text-muted">All test metrics</summary>
            <div className="mt-2"><Table head={["Metric", "Model", "Baseline"]}>{metricRows.map((k) => <tr key={k}><Td>{k}</Td><Td>{num(exp.test_metrics[k])}</Td><Td>{num(exp.baseline_test_metrics[k])}</Td></tr>)}</Table></div>
          </details>
        )}
      </section>

      {win && win.gap != null && (
        <Card title="Did it memorise the training data?">
          <div className="grid gap-4 sm:grid-cols-3">
            <Stat label="Score on training rows" value={num(win.train_score)} />
            <Stat label="Score on unseen rows (cross-validated)" value={num(win.cv_score)} />
            <Stat label="Gap" value={<>{num(win.gap)} <Badge tone={bigGap ? "bad" : "ok"}>{bigGap ? "large" : "small"}</Badge></>} />
          </div>
          <p className="mt-3 text-xs text-muted">A large gap means the model learned its training rows rather than the pattern, and will do worse on new data than its training score suggests.</p>
        </Card>
      )}

      <Card title="How far to trust the numbers"><Trust card={card} /></Card>

      <Card title="What drives the predictions">
        {imp?.features?.length ? (
          <>
            <div style={{ height: Math.min(60 + 30 * imp.features.length, 480) }} role="img" aria-label="Bar chart of how much each column matters">
              <ResponsiveContainer><BarChart data={imp.features} layout="vertical" margin={{ left: 16 }}><CartesianGrid horizontal={false} stroke="var(--color-line)" /><XAxis type="number" tick={{ fontSize: 12 }} /><YAxis type="category" dataKey="feature" width={120} tick={{ fontSize: 12 }} /><Tooltip /><Bar dataKey="importance" fill={COLORS.a} radius={[0, 4, 4, 0]} /></BarChart></ResponsiveContainer>
            </div>
            <p className="mt-2 text-xs text-muted">{imp.unit}, measured on {num(imp.rows_used)} unseen rows. This describes the model; it does not prove a column causes the outcome.</p>
          </>
        ) : <p className="text-sm text-muted">Not available: {imp?.reason ?? ""}</p>}
      </Card>

      {points.length > 0 && (
        <Card title="Would more data help?">
          <div style={{ height: 240 }} role="img" aria-label="Line chart of score against amount of training data">
            <ResponsiveContainer><LineChart data={points}><CartesianGrid stroke="var(--color-line)" /><XAxis dataKey="n_train" tick={{ fontSize: 12 }} /><YAxis tick={{ fontSize: 12 }} /><Tooltip /><Legend /><Line dataKey="train_score" name="Training" stroke={COLORS.a} dot={false} strokeWidth={2} /><Line dataKey="validation_score" name="Validation" stroke={COLORS.b} dot={false} strokeWidth={2} strokeDasharray="5 3" /></LineChart></ResponsiveContainer>
          </div>
          <p className="mt-2 text-sm text-muted">{c.learning_curve?.verdict}</p>
        </Card>
      )}

      {(c.weak_segments ?? []).length > 0 && (
        <Card title="Where it is less accurate">
          <Table head={Object.keys(c.weak_segments![0]).filter((k) => typeof c.weak_segments![0][k] !== "object")}>
            {c.weak_segments!.map((w, i) => <tr key={i}>{Object.keys(c.weak_segments![0]).filter((k) => typeof c.weak_segments![0][k] !== "object").map((k) => <Td key={k}>{typeof w[k] === "number" ? num(w[k]) : String(w[k] ?? "")}</Td>)}</tr>)}
          </Table>
        </Card>
      )}

      <Card title="Limits to keep in mind"><ul className="list-disc space-y-1 pl-6 text-sm">{(c.limitations ?? []).map((l, i) => <li key={i}>{l}</li>)}</ul></Card>
    </>
  );
}

function Trust({ card }: { card: CardResponse }) {
  const unc = card.uncertainty ?? {};
  if (card.task === "regression" || card.task === "forecast") {
    return unc.status === "applied" ? (
      <p className="text-sm">Each prediction comes with a range intended to hold the true value <b>{pct(unc.coverage)}</b> of the time. On the held-out test rows it held <b>{pct(unc.test_coverage)}</b> of the time.</p>
    ) : <p className="text-sm text-muted">No prediction ranges: {unc.reason ?? "not available"}</p>;
  }
  if (unc.status === "applied" || unc.status === "not_needed") {
    return (
      <div className="text-sm">
        <p>Predicted probabilities are {unc.status === "applied" ? "adjusted so they match how often the model is right" : "already well matched to how often the model is right"}.</p>
        {unc.brier_test_before != null && unc.brier_test_after != null && <p className="mt-1 text-xs text-muted">Brier score on test rows (lower is better): {num(unc.brier_test_before)} before, {num(unc.brier_test_after)} after adjusting.</p>}
      </div>
    );
  }
  return <p className="text-sm text-muted">Probabilities could not be calibrated: {unc.reason ?? "not available"}. Read them as scores, not chances.</p>;
}
