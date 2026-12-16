"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, CircleAlert, CircleCheck, CircleX } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { Badge, Button, Card, Field, Notice, PageHeader, Select, Spinner, Stat, Table, Td } from "@/components/ui";
import { api, ApiError } from "@/lib/api";
import { num } from "@/lib/format";

type Check = { id: string; title: string; status: "pass" | "warn" | "fail"; message: string; findings?: { column?: string; message: string }[] };
type Report = {
  rows: number;
  columns_count: number;
  summary: { suitable: boolean; headline: string; warnings: unknown[]; passed: number; incomplete?: boolean };
  sampling: { note: string };
  checks: Check[];
  excluded_columns?: Record<string, { reason: string; detail?: string }>;
  columns: { name: string; kind: string; role: string; null_pct: number; n_unique: number; flags: string[] }[];
  skipped?: { id: string; reason: string }[];
};
type ReportResponse =
  | { status: "ready"; report: Report }
  | { status: "pending"; progress?: number; message?: string }
  | { status: "failed"; error: string };

const ANY = "";
const icon = { pass: <CircleCheck className="h-4 w-4 text-ok" />, warn: <CircleAlert className="h-4 w-4 text-warn" />, fail: <CircleX className="h-4 w-4 text-bad" /> };

export default function DatasetReport() {
  const { id } = useParams<{ id: string }>();
  const qc = useQueryClient();
  const ds = useQuery({ queryKey: ["dataset", id], queryFn: () => api<{ name: string; columns: { name: string }[] }>(`/datasets/${id}`) });
  const [target, setTarget] = useState(ANY);
  const [task, setTask] = useState("classification");
  const params = target === ANY ? "" : `?target=${encodeURIComponent(target)}&task=${task}`;
  const key = ["report", id, target, task];
  const report = useQuery({
    queryKey: key,
    queryFn: async (): Promise<ReportResponse | null> => {
      try {
        return await api<ReportResponse>(`/datasets/${id}/report${params}`);
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) return null;
        throw e;
      }
    },
    refetchInterval: (q) => (q.state.data?.status === "pending" ? 1500 : false),
  });
  const analyze = useMutation({
    mutationFn: () => api(`/datasets/${id}/analyze`, { json: target === ANY ? {} : { target, task } }),
    onSuccess: () => qc.invalidateQueries({ queryKey: key }),
  });
  const r = report.data;
  return (
    <>
      <Link href="/app/datasets" className="mb-3 inline-flex items-center gap-1 text-sm text-muted hover:text-ink"><ArrowLeft className="h-4 w-4" /> Datasets</Link>
      <PageHeader title={ds.data ? `Quality report: ${ds.data.name}` : "Quality report"} sub="Is this data good enough to learn from? Every check shows pass, warn or fail with the number behind it." />
      <Card className="mb-6">
        <div className="flex flex-wrap items-end gap-4">
          <div className="w-64"><Field label="Goal: predict this column"><Select value={target} onChange={(e) => setTarget(e.target.value)}><option value={ANY}>No goal yet (check the data only)</option>{ds.data?.columns.map((c) => <option key={c.name}>{c.name}</option>)}</Select></Field></div>
          {target !== ANY && <div className="w-44"><Field label="Problem type"><Select value={task} onChange={(e) => setTask(e.target.value)}><option value="classification">Category</option><option value="regression">Number</option></Select></Field></div>}
          <Button onClick={() => analyze.mutate()} busy={analyze.isPending || r?.status === "pending"}>{r?.status === "ready" ? "Analyse again" : "Analyse"}</Button>
        </div>
        {analyze.isError && <div className="mt-3"><Notice>{(analyze.error as ApiError).message}</Notice></div>}
      </Card>
      {report.isPending ? <Spinner /> : r === null || r === undefined ? (
        <Notice tone="info">No report for this goal yet. Press Analyse.</Notice>
      ) : r.status === "pending" ? (
        <Notice tone="info">Analysing{r.message ? `: ${r.message}` : "…"}</Notice>
      ) : r.status === "failed" ? (
        <Notice>The analysis did not finish: {r.error}</Notice>
      ) : (
        <Body report={r.report} />
      )}
    </>
  );
}

function Body({ report }: { report: Report }) {
  const s = report.summary;
  const notPassed = report.checks.filter((c) => c.status !== "pass");
  const passed = report.checks.filter((c) => c.status === "pass");
  return (
    <div className="space-y-6">
      <Notice tone={s.suitable ? (s.warnings.length ? "info" : "ok") : "bad"}>{s.headline}{s.incomplete && " Some checks could not run, so this report is incomplete."}</Notice>
      <div className="grid gap-4 sm:grid-cols-3">
        <Stat label="Rows" value={num(report.rows)} note={report.sampling.note} />
        <Stat label="Columns" value={num(report.columns_count)} />
        <Stat label="Checks passed" value={`${s.passed} of ${report.checks.length}`} />
      </div>
      {notPassed.length > 0 && (
        <Card title="Needs your attention">
          <ul className="space-y-4">
            {notPassed.map((c) => (
              <li key={c.id}>
                <div className="flex items-center gap-2 font-medium">{icon[c.status]} {c.title}</div>
                <p className="mt-1 text-sm text-muted">{c.message}</p>
                {c.findings && c.findings.length > 0 && (
                  <ul className="mt-2 list-disc space-y-0.5 pl-6 text-sm">
                    {c.findings.slice(0, 8).map((f, i) => <li key={i}>{f.column && <b>{f.column}: </b>}{f.message}</li>)}
                  </ul>
                )}
              </li>
            ))}
          </ul>
        </Card>
      )}
      {passed.length > 0 && (
        <Card title={`${passed.length} checks passed`}>
          <ul className="space-y-1.5 text-sm">{passed.map((c) => <li key={c.id} className="flex gap-2">{icon.pass}<span><b>{c.title}:</b> <span className="text-muted">{c.message}</span></span></li>)}</ul>
        </Card>
      )}
      {report.excluded_columns && Object.keys(report.excluded_columns).length > 0 && (
        <Card title="Columns the studio will not train on">
          <Table head={["Column", "Why", "Detail"]}>
            {Object.entries(report.excluded_columns).map(([k, v]) => <tr key={k}><Td className="font-medium">{k}</Td><Td>{v.reason}</Td><Td className="text-muted">{v.detail}</Td></tr>)}
          </Table>
        </Card>
      )}
      <Card title="Columns">
        <Table head={["Column", "Type", "Role", "Missing %", "Distinct", "Flags"]}>
          {report.columns.map((c) => (
            <tr key={c.name}><Td className="font-medium">{c.name}</Td><Td>{c.kind}</Td><Td>{c.role}</Td><Td>{num(c.null_pct)}</Td><Td>{num(c.n_unique)}</Td><Td>{c.flags.map((f) => <span key={f} className="mr-1"><Badge tone="warn">{f}</Badge></span>)}</Td></tr>
          ))}
        </Table>
      </Card>
      {report.skipped && report.skipped.length > 0 && (
        <details className="text-sm text-muted"><summary className="cursor-pointer">Checks that did not apply</summary><ul className="mt-2 list-disc pl-6">{report.skipped.map((k) => <li key={k.id}>{k.id}: {k.reason}</li>)}</ul></details>
      )}
    </div>
  );
}
