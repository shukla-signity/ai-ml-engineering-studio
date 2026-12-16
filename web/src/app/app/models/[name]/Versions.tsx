"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Badge, Button, Card, Field, Input, Notice, Select, Spinner, Table, Td } from "@/components/ui";
import { api, ApiError, ModelVersion } from "@/lib/api";
import { num, shortDate } from "@/lib/format";

const tone = { production: "ok", candidate: "warn", archived: "neutral", rejected: "bad" } as const;
const ACTION: Record<string, string> = { registered: "registered", promoted: "promoted", rolled_back: "rolled back", rejected: "rejected" };
type Decision = { retrain: boolean; summary: string; old_rows: number; new_rows: number; checks: { triggered: boolean; message: string }[] };
type Event = { created_at: string; action: string; version: number; from_version: number | null; forced: boolean; reason: string | null };

export default function Versions({ name, versions, admin }: { name: string; versions: ModelVersion[]; admin: boolean }) {
  const qc = useQueryClient();
  const enc = encodeURIComponent(name);
  const refresh = () => { qc.invalidateQueries({ queryKey: ["versions", name] }); qc.invalidateQueries({ queryKey: ["models"] }); qc.invalidateQueries({ queryKey: ["history", name] }); };
  const candidates = versions.filter((v) => v.status === "candidate");
  const archived = versions.filter((v) => v.status === "archived");
  const prod = versions.find((v) => v.status === "production");
  const [pv, setPv] = useState("");
  const [reason, setReason] = useState("");
  const [force, setForce] = useState(false);
  const [rv, setRv] = useState("");
  const [why, setWhy] = useState("");
  const promote = useMutation({
    mutationFn: () => api(`/models/${enc}/versions/${pv || candidates[0].version}/promote`, { json: { force, reason: reason || null } }),
    onSuccess: () => { setReason(""); setForce(false); refresh(); },
  });
  const rollback = useMutation({
    mutationFn: () => api(`/models/${enc}/rollback`, { json: { to_version: Number(rv || archived[0].version), reason: why || null } }),
    onSuccess: () => { setWhy(""); refresh(); },
  });
  return (
    <div className="space-y-6">
      <p className="text-sm text-muted">One version serves predictions. A newer version must pass its checks and beat the serving one on the same unseen rows before it can replace it, and the old one is kept so you can go back.</p>
      <Card title="Versions">
        <Table head={["Version", "Status", "Passed checks", "Score", "Compared with serving", "Created"]}>
          {versions.map((v) => (
            <tr key={v.version}>
              <Td className="font-medium">v{v.version}</Td>
              <Td><Badge tone={tone[v.status]}>{v.status === "production" ? "serving" : v.status}</Badge></Td>
              <Td>{v.gate_passed ? "yes" : "no"}</Td>
              <Td>{v.primary_metric}: {num(v.metrics?.[v.primary_metric])}</Td>
              <Td className="max-w-xs text-muted">{v.comparison?.note ?? v.comparison?.reason ?? ""}</Td>
              <Td className="text-muted">{shortDate(v.created_at)}</Td>
            </tr>
          ))}
        </Table>
      </Card>
      {!admin && <p className="text-xs text-muted">Only an owner or admin can promote or roll back.</p>}
      {admin && candidates.length > 0 && (
        <Card title="Promote a candidate">
          <form className="max-w-md space-y-4" onSubmit={(e) => { e.preventDefault(); promote.mutate(); }}>
            {promote.isError && <Notice>{(promote.error as ApiError).message}</Notice>}
            {promote.isSuccess && <Notice tone="ok">Done. That version is now serving.</Notice>}
            <Field label="Version"><Select value={pv || candidates[0].version} onChange={(e) => setPv(e.target.value)}>{candidates.map((v) => <option key={v.version} value={v.version}>v{v.version}</option>)}</Select></Field>
            <Field label="Reason (kept in the history)"><Input value={reason} onChange={(e) => setReason(e.target.value)} /></Field>
            <label className="flex items-start gap-2 text-sm"><input type="checkbox" className="mt-1" checked={force} onChange={(e) => setForce(e.target.checked)} />Override the comparison with the serving model (the passed checks are never overridden)</label>
            <Button type="submit" busy={promote.isPending}>Promote</Button>
          </form>
        </Card>
      )}
      {admin && prod && archived.length > 0 && (
        <Card title="Roll back">
          <form className="max-w-md space-y-4" onSubmit={(e) => { e.preventDefault(); if (confirm(`Serve v${rv || archived[0].version} instead of v${prod.version}?`)) rollback.mutate(); }}>
            {rollback.isError && <Notice>{(rollback.error as ApiError).message}</Notice>}
            <Field label="Go back to"><Select value={rv || archived[0].version} onChange={(e) => setRv(e.target.value)}>{archived.map((v) => <option key={v.version} value={v.version}>v{v.version}</option>)}</Select></Field>
            <Field label="Reason (kept in the history)"><Input value={why} onChange={(e) => setWhy(e.target.value)} /></Field>
            <Button type="submit" variant="ghost" busy={rollback.isPending}>Roll back</Button>
          </form>
        </Card>
      )}
      <Retrain name={name} />
      <History name={name} />
    </div>
  );
}

function Retrain({ name }: { name: string }) {
  const enc = encodeURIComponent(name);
  const qc = useQueryClient();
  const check = useQuery({ queryKey: ["retrain", name], queryFn: () => api<{ base_version: number; decision: Decision }>(`/models/${enc}/retrain-check`), retry: false });
  const go = useMutation({ mutationFn: () => api<{ job_id: number }>(`/models/${enc}/retrain`, { json: {} }), onSuccess: () => qc.invalidateQueries({ queryKey: ["versions", name] }) });
  const d = check.data?.decision;
  return (
    <Card title="Retraining">
      {check.isPending ? <Spinner /> : check.isError || !d ? (
        <p className="text-sm text-muted">{(check.error as ApiError | null)?.message ?? "Not available."}</p>
      ) : (
        <div className="space-y-3">
          <Notice tone={d.retrain ? "info" : "ok"}>{d.retrain ? "Worth retraining: " : "No need to retrain yet: "}{d.summary}</Notice>
          <p className="text-sm text-muted">Serving version v{check.data!.base_version} was trained on {num(d.old_rows)} rows; the newest data has {num(d.new_rows)}.</p>
          <ul className="space-y-1 text-sm">{d.checks.map((c, i) => <li key={i}>{c.triggered ? "🔔" : "•"} {c.message}</li>)}</ul>
          {go.isError && <Notice>{(go.error as ApiError).message}</Notice>}
          {go.isSuccess && <Notice tone="ok">Training started. When it finishes it appears under Versions as a candidate; it does not replace the serving model until you promote it.</Notice>}
          <Button onClick={() => go.mutate()} busy={go.isPending} disabled={!d.retrain}>Train a new version on the newest data</Button>
        </div>
      )}
    </Card>
  );
}

function History({ name }: { name: string }) {
  const h = useQuery({ queryKey: ["history", name], queryFn: () => api<{ events: Event[] }>(`/models/${encodeURIComponent(name)}/history`) });
  if (!h.data?.events.length) return null;
  return (
    <details className="rounded-xl border border-line bg-surface p-5 text-sm shadow-sm">
      <summary className="cursor-pointer font-semibold">History</summary>
      <div className="mt-3">
        <Table head={["When", "What", "Version", "From", "Forced", "Reason"]}>
          {h.data.events.map((e, i) => <tr key={i}><Td>{shortDate(e.created_at)}</Td><Td>{ACTION[e.action] ?? e.action}</Td><Td>v{e.version}</Td><Td>{e.from_version ? `v${e.from_version}` : ""}</Td><Td>{e.forced ? "yes" : ""}</Td><Td>{e.reason}</Td></tr>)}
        </Table>
      </div>
    </details>
  );
}
