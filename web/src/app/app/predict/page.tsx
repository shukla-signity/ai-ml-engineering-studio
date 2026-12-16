"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Button, Card, Empty, Field, Input, Notice, PageHeader, Select, Spinner, Table, Td } from "@/components/ui";
import { api, ApiError, ModelSummary } from "@/lib/api";
import { num, parseCsv, pct, toCsv } from "@/lib/format";

type Meta = { task_type: string; target: string; numeric_features: string[]; categorical_features: string[]; classes: unknown[] | null };
type Result = {
  prediction: unknown;
  prediction_id?: number;
  probabilities?: Record<string, number>;
  interval?: { lower: number; upper: number; coverage: number };
  explanation?: { top: { feature: string; value: unknown; contribution: number }[] };
};
type Out = {
  results?: Result[];
  warnings?: { message: string }[];
  calibration?: { status?: string };
  explanation?: { unit?: string; note?: string; reason?: string };
  forecast?: { series: string; ds: string; y: number; lower?: number; upper?: number }[];
  uncertainty?: { status?: string; coverage?: number };
};
const MAX_ROWS = 1000;
const EXPLAIN_ROWS = 100;

export default function Predict() {
  const models = useQuery({ queryKey: ["models"], queryFn: () => api<{ models: ModelSummary[] }>("/models") });
  const live = (models.data?.models ?? []).filter((m) => m.production_version !== null);
  const [name, setName] = useState("");
  const meta = useQuery({ queryKey: ["model-meta", name], queryFn: () => api<Meta>(`/models/${encodeURIComponent(name)}`), enabled: !!name });
  return (
    <>
      <PageHeader title="Predict" sub="Ask the model that is serving now about one case or a whole CSV, see how sure it is and what drove each answer." />
      {models.isPending ? <Spinner /> : live.length === 0 ? (
        <Empty title="No model is serving yet">Train a model and promote it first.</Empty>
      ) : (
        <div className="space-y-6">
          <div className="w-72"><Field label="Model"><Select value={name} onChange={(e) => setName(e.target.value)}><option value="">Choose…</option>{live.map((m) => <option key={m.name} value={m.name}>{m.name} (v{m.production_version})</option>)}</Select></Field></div>
          {meta.isPending && name ? <Spinner /> : meta.data && (meta.data.task_type === "forecast" ? <Forecast name={name} /> : <Cases name={name} meta={meta.data} />)}
        </div>
      )}
    </>
  );
}

function Cases({ name, meta }: { name: string; meta: Meta }) {
  const [mode, setMode] = useState<"one" | "csv">("one");
  const features = [...meta.numeric_features, ...meta.categorical_features];
  return (
    <>
      <div role="tablist" className="flex gap-2">
        {([["one", "One case"], ["csv", "A CSV of cases"]] as const).map(([k, l]) => <Button key={k} variant={mode === k ? "primary" : "ghost"} role="tab" aria-selected={mode === k} onClick={() => setMode(k)}>{l}</Button>)}
      </div>
      {mode === "one" ? <One name={name} meta={meta} features={features} /> : <Many name={name} features={features} />}
      <Outcomes name={name} meta={meta} />
    </>
  );
}

const post = (name: string, rows: Record<string, unknown>[], explain: boolean) =>
  api<Out>(`/models/${encodeURIComponent(name)}/predict`, { json: { rows, explain } });

function One({ name, meta, features }: { name: string; meta: Meta; features: string[] }) {
  const [vals, setVals] = useState<Record<string, string>>({});
  const [explain, setExplain] = useState(true);
  const run = useMutation({ mutationFn: () => post(name, [Object.fromEntries(Object.entries(vals).filter(([, v]) => v.trim()).map(([k, v]) => [k, v.trim()]))], explain) });
  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <Card title="Input">
        <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
          <p className="text-xs text-muted">Leave a box empty if you do not know the value: it is filled in with a typical one.</p>
          {run.isError && <Notice>{(run.error as ApiError).message}</Notice>}
          <div className="grid gap-3 sm:grid-cols-2">
            {features.map((f) => <Field key={f} label={`${f} (${meta.numeric_features.includes(f) ? "number" : "text"})`}><Input value={vals[f] ?? ""} onChange={(e) => setVals({ ...vals, [f]: e.target.value })} /></Field>)}
          </div>
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={explain} onChange={(e) => setExplain(e.target.checked)} />Show what drove the answer</label>
          <Button type="submit" busy={run.isPending}>Predict</Button>
        </form>
      </Card>
      <Card title="Result">{run.data?.results ? <Single out={run.data} target={meta.target} /> : <p className="text-sm text-muted">The prediction appears here.</p>}</Card>
    </div>
  );
}

function Single({ out, target }: { out: Out; target: string }) {
  const res = out.results![0];
  const probs = res.probabilities ? Object.entries(res.probabilities).map(([k, v]) => ({ k, v })).sort((a, b) => b.v - a.v) : null;
  const top = res.explanation?.top.map((t) => ({ ...t, label: `${t.feature} = ${String(t.value)}` }));
  return (
    <div className="space-y-4">
      <div><div className="text-xs uppercase tracking-wide text-muted">Predicted {target}</div><div className="text-3xl font-semibold">{typeof res.prediction === "number" ? num(res.prediction) : String(res.prediction)}</div></div>
      {probs && (
        <>
          <div style={{ height: 40 + 28 * probs.length }} role="img" aria-label="Chance of each answer"><ResponsiveContainer><BarChart data={probs} layout="vertical"><XAxis type="number" domain={[0, 1]} tickFormatter={(v) => pct(v)} tick={{ fontSize: 12 }} /><YAxis type="category" dataKey="k" width={90} tick={{ fontSize: 12 }} /><Tooltip formatter={(v) => pct(v)} /><Bar dataKey="v" fill="var(--color-brand)" radius={[0, 4, 4, 0]} /></BarChart></ResponsiveContainer></div>
          <p className="text-xs text-muted">{out.calibration?.status === "applied" ? "Chances are adjusted to match how often the model was right in testing." : "Chances are the model's own scores and may be over- or under-confident."}</p>
        </>
      )}
      {res.interval ? <p className="text-sm"><b>{pct(res.interval.coverage)} range:</b> {num(res.interval.lower)} to {num(res.interval.upper)}. The true value should fall inside a range like this about {pct(res.interval.coverage)} of the time.</p> : !probs && <p className="text-xs text-muted">No range is available for this model.</p>}
      {out.warnings?.map((w, i) => <Notice key={i} tone="info">{w.message}</Notice>)}
      {top ? (
        <div>
          <div className="mb-1 text-sm font-medium">What drove it <span className="font-normal text-muted">(right pushes up, left pushes down)</span></div>
          <div style={{ height: 40 + 30 * top.length }} role="img" aria-label="What pushed the answer up or down"><ResponsiveContainer><BarChart data={top} layout="vertical" margin={{ left: 16 }}><CartesianGrid horizontal={false} stroke="var(--color-line)" /><XAxis type="number" tick={{ fontSize: 12 }} /><YAxis type="category" dataKey="label" width={150} tick={{ fontSize: 12 }} /><Tooltip /><Bar dataKey="contribution" radius={4}>{top.map((t, i) => <Cell key={i} fill={t.contribution >= 0 ? "var(--color-brand)" : "var(--color-warn)"} />)}</Bar></BarChart></ResponsiveContainer></div>
          <p className="text-xs text-muted">In {out.explanation?.unit}. {out.explanation?.note}</p>
        </div>
      ) : out.explanation?.reason && <p className="text-xs text-muted">{out.explanation.reason}</p>}
      {res.prediction_id != null && <p className="text-xs text-muted">Prediction id <b>{res.prediction_id}</b>: use it to report the real outcome below.</p>}
    </div>
  );
}

function Many({ name, features }: { name: string; features: string[] }) {
  const [parsed, setParsed] = useState<ReturnType<typeof parseCsv> | null>(null);
  const [fileErr, setFileErr] = useState<string | null>(null);
  const run = useMutation({ mutationFn: () => post(name, parsed!.rows, parsed!.rows.length <= EXPLAIN_ROWS) });
  const table = run.data?.results && parsed ? run.data.results.map((r, i) => ({
    ...parsed.rows[i],
    prediction: r.prediction,
    ...(r.probabilities ? { confidence: Math.max(...Object.values(r.probabilities)) } : {}),
    ...(r.interval ? { lower: r.interval.lower, upper: r.interval.upper } : {}),
    prediction_id: r.prediction_id,
  })) : null;
  const download = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([toCsv(table!)], { type: "text/csv" }));
    a.download = "predictions.csv";
    a.click();
    URL.revokeObjectURL(a.href);
  };
  return (
    <Card title="A CSV of cases">
      <p className="mb-3 text-sm text-muted">A CSV with some of these columns: {features.join(", ")}. Up to {MAX_ROWS} rows.</p>
      <input type="file" accept=".csv,text/csv" aria-label="CSV of cases" onChange={async (e) => {
        run.reset(); setFileErr(null); setParsed(null);
        const f = e.target.files?.[0];
        if (!f) return;
        const p = parseCsv(await f.text(), MAX_ROWS);
        if (!p.columns.some((c) => features.includes(c))) setFileErr("None of the model's input columns are in this file.");
        else setParsed(p);
      }} />
      {fileErr && <div className="mt-3"><Notice>{fileErr}</Notice></div>}
      {parsed && parsed.total > MAX_ROWS && <div className="mt-3"><Notice tone="info">Only the first {MAX_ROWS} of {parsed.total} rows are used.</Notice></div>}
      {run.isError && <div className="mt-3"><Notice>{(run.error as ApiError).message}</Notice></div>}
      {parsed && !table && <div className="mt-3"><Button onClick={() => run.mutate()} busy={run.isPending}>Predict {parsed.rows.length} rows</Button></div>}
      {table && (
        <div className="mt-4 space-y-3">
          <Button variant="ghost" onClick={download}>Download results</Button>
          {run.data?.warnings?.slice(0, 10).map((w, i) => <Notice key={i} tone="info">{w.message}</Notice>)}
          <div className="max-h-96 overflow-auto"><Table head={Object.keys(table[0])}>{table.slice(0, 200).map((r, i) => <tr key={i}>{Object.keys(table[0]).map((k) => <Td key={k}>{typeof (r as Record<string, unknown>)[k] === "number" ? num((r as Record<string, unknown>)[k]) : String((r as Record<string, unknown>)[k] ?? "")}</Td>)}</tr>)}</Table></div>
          {table.length > 200 && <p className="text-xs text-muted">Showing the first 200 rows; the download has all {table.length}.</p>}
        </div>
      )}
    </Card>
  );
}

function Forecast({ name }: { name: string }) {
  const run = useMutation({ mutationFn: () => post(name, [{}], false) });
  const series = run.data?.forecast ? [...new Set(run.data.forecast.map((p) => p.series))] : [];
  return (
    <Card title="Forecast">
      <p className="mb-3 text-sm text-muted">This model forecasts the coming periods; there is nothing to enter.</p>
      {run.isError && <Notice>{(run.error as ApiError).message}</Notice>}
      <Button onClick={() => run.mutate()} busy={run.isPending}>Show the forecast</Button>
      {series.map((s) => (
        <div key={s} className="mt-5"><div className="mb-1 text-sm font-medium">{s}</div>
          <div style={{ height: 240 }} role="img" aria-label={`Forecast for ${s}`}><ResponsiveContainer><LineChart data={run.data!.forecast!.filter((p) => p.series === s)}><CartesianGrid stroke="var(--color-line)" /><XAxis dataKey="ds" tick={{ fontSize: 12 }} /><YAxis tick={{ fontSize: 12 }} /><Tooltip /><Line dataKey="upper" stroke="var(--color-line)" dot={false} /><Line dataKey="y" stroke="var(--color-brand)" strokeWidth={2} dot={false} /><Line dataKey="lower" stroke="var(--color-line)" dot={false} /></LineChart></ResponsiveContainer></div>
        </div>
      ))}
      {run.data?.uncertainty?.status === "applied" && <p className="mt-3 text-xs text-muted">The band is a {pct(run.data.uncertainty.coverage)} range; wider later on.</p>}
    </Card>
  );
}

function Outcomes({ name, meta }: { name: string; meta: Meta }) {
  const [pid, setPid] = useState("");
  const [actual, setActual] = useState("");
  const rec = useMutation({
    mutationFn: () => api<{ unknown_prediction_ids: number[] }>(`/models/${encodeURIComponent(name)}/actuals`, { json: { actuals: [{ prediction_id: Number(pid), actual: meta.classes ? actual : Number(actual) }] } }),
  });
  const unknown = rec.data?.unknown_prediction_ids.length;
  return (
    <details className="rounded-xl border border-line bg-surface p-5 shadow-sm">
      <summary className="cursor-pointer text-sm font-semibold">Tell the model what really happened</summary>
      <form className="mt-4 max-w-sm space-y-4" onSubmit={(e) => { e.preventDefault(); rec.mutate(); }}>
        <p className="text-xs text-muted">Once outcomes are known, record them here by prediction id. The monitor then compares live accuracy with what was measured in testing.</p>
        {rec.isError && <Notice>{(rec.error as ApiError).message}</Notice>}
        {unknown ? <Notice>That prediction id was not found for this model.</Notice> : rec.isSuccess && <Notice tone="ok">Recorded.</Notice>}
        <Field label="Prediction id"><Input type="number" min={1} required value={pid} onChange={(e) => setPid(e.target.value)} /></Field>
        <Field label="What happened">
          {meta.classes ? <Select required value={actual} onChange={(e) => setActual(e.target.value)}><option value="">Choose…</option>{meta.classes.map((c) => <option key={String(c)}>{String(c)}</option>)}</Select>
            : <Input type="number" step="any" required value={actual} onChange={(e) => setActual(e.target.value)} />}
        </Field>
        <Button type="submit" busy={rec.isPending}>Record outcome</Button>
      </form>
    </details>
  );
}
