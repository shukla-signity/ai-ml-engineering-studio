"use client";

import { useQuery } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Card, Notice, Spinner, Stat, Table, Td } from "@/components/ui";
import { api, ApiError, ModelVersion } from "@/lib/api";
import { num } from "@/lib/format";

type Candidate = { label: string; status: string; selected: boolean; cv_score: number | null; cv_std: number | null; train_score: number | null; gap: number | null; fit_seconds: number | null; note: string | null };
type Exp = {
  winner: string;
  primary_metric: string;
  gate: { passed: boolean; checks: { status: string; reason: string }[] };
  split: Record<string, unknown>;
  candidates: Candidate[];
  selection: { reasons?: string[]; skipped?: { id?: string; reason?: string }[] };
  test_metrics: Record<string, unknown>;
  baseline_test_metrics: Record<string, unknown>;
  task_spec?: Record<string, unknown>;
};
const mark: Record<string, string> = { pass: "✅", warn: "⚠️", fail: "❌" };

/** How a model was chosen: every algorithm tried, how each scored on unseen data, why the winner won. */
export default function Experiments({ version }: { version: ModelVersion }) {
  const q = useQuery({
    queryKey: ["experiment", version.model_id],
    queryFn: async () => {
      try { return await api<Exp>(`/models/${version.model_id}/experiment`); } catch (e) { if (e instanceof ApiError && e.status === 404) return null; throw e; }
    },
  });
  if (q.isPending) return <Spinner />;
  const e = q.data;
  if (!e) return <Notice tone="info">No experiment was recorded for this model.</Notice>;
  const scored = e.candidates.filter((k) => k.cv_score !== null).map((k) => ({ algorithm: k.label, score: k.cv_score }));
  const metrics = Object.keys(e.test_metrics).filter((k) => typeof e.test_metrics[k] === "number");
  return (
    <div className="space-y-6">
      <p className="text-sm text-muted">A baseline (a trivial guess) is always included. A model is only used if it beats that baseline on rows it never saw during training. Showing v{version.version}.</p>
      {e.gate.passed ? <Notice tone="ok">Winner: <b>{e.winner}</b>. It passed every promotion check.</Notice> : <Notice>Winner: <b>{e.winner}</b>, but it did not pass the promotion checks, so it should not be used for decisions.</Notice>}
      <div className="grid gap-4 sm:grid-cols-3">
        <Stat label="Compared on" value={e.primary_metric} />
        <Stat label="Algorithms tried" value={e.candidates.filter((k) => k.status !== "skipped").length} />
        <Stat label="Held-out test rows" value={num(e.split.n_test)} />
      </div>
      <Card title="Promotion checks"><ul className="space-y-1 text-sm">{e.gate.checks.map((c, i) => <li key={i}>{mark[c.status] ?? "•"} {c.reason}</li>)}</ul></Card>
      <Card title="Candidates">
        <p className="mb-3 text-xs text-muted">Scores are cross-validated on the training rows, then the winner is scored once on the held-out test rows. “Gap” is how much better a model looks on its own training data than on unseen data: a large gap means it memorised.</p>
        <Table head={["Algorithm", "Result", "CV score", "± std", "Train score", "Gap", "Seconds", "Note"]}>
          {e.candidates.map((k) => (
            <tr key={k.label}><Td className="font-medium">{k.label} {k.selected && <Badge tone="ok">selected</Badge>}</Td><Td>{k.status}</Td><Td>{num(k.cv_score)}</Td><Td>{num(k.cv_std)}</Td><Td>{num(k.train_score)}</Td><Td>{num(k.gap)}</Td><Td>{num(k.fit_seconds)}</Td><Td className="max-w-xs text-muted">{k.note}</Td></tr>
          ))}
        </Table>
        {scored.length > 0 && (
          <div className="mt-4" style={{ height: 240 }} role="img" aria-label="Cross-validated score of each algorithm">
            <ResponsiveContainer><BarChart data={scored}><CartesianGrid vertical={false} stroke="var(--color-line)" /><XAxis dataKey="algorithm" tick={{ fontSize: 12 }} /><YAxis tick={{ fontSize: 12 }} /><Tooltip /><Bar dataKey="score" fill="var(--color-brand)" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer>
          </div>
        )}
      </Card>
      {e.selection.reasons && e.selection.reasons.length > 0 && <Card title="Why this one"><ul className="list-disc space-y-1 pl-6 text-sm">{e.selection.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul></Card>}
      <Card title="Test result">
        <Table head={["Metric", "Model", "Baseline"]}>{metrics.map((k) => <tr key={k}><Td>{k}</Td><Td>{num(e.test_metrics[k])}</Td><Td>{num(e.baseline_test_metrics[k])}</Td></tr>)}</Table>
      </Card>
      {e.selection.skipped && e.selection.skipped.length > 0 && (
        <details className="text-sm text-muted"><summary className="cursor-pointer">Algorithms not tried</summary><ul className="mt-2 list-disc pl-6">{e.selection.skipped.map((s, i) => <li key={i}>{s.id}: {s.reason}</li>)}</ul></details>
      )}
      <details className="text-sm text-muted"><summary className="cursor-pointer">How the data was split</summary><pre className="mt-2 overflow-auto rounded-lg bg-bg p-3 text-xs">{JSON.stringify(e.split, null, 2)}</pre></details>
      {e.task_spec && <details className="text-sm text-muted"><summary className="cursor-pointer">The task this was trained for</summary><pre className="mt-2 overflow-auto rounded-lg bg-bg p-3 text-xs">{JSON.stringify(e.task_spec, null, 2)}</pre></details>}
    </div>
  );
}
