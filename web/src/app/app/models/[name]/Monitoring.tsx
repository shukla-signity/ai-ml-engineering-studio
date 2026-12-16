"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Badge, Button, Card, Notice, Spinner, Stat, Table, Td } from "@/components/ui";
import { api, ApiError, ModelVersion } from "@/lib/api";
import { num } from "@/lib/format";
import AlertList from "@/components/AlertList";

type Mon = {
  logged: number;
  actuals: number;
  open_alerts: number;
  retention_days: number;
  latest_run: null | {
    status: string;
    drift: boolean;
    ran_at: string;
    report: {
      message?: string;
      performance?: { level?: string; message?: string };
      features?: { feature: string; psi: number; level: string; missing_rate?: number; reference_missing_rate?: number }[];
    };
  };
};
const levelTone = { stable: "ok", warning: "warn", drift: "bad" } as const;

export default function Monitoring({ name, production, admin }: { name: string; production?: ModelVersion; admin: boolean }) {
  const qc = useQueryClient();
  const enc = encodeURIComponent(name);
  const mon = useQuery({ queryKey: ["monitoring", name], queryFn: () => api<Mon>(`/models/${enc}/monitoring`), enabled: !!production, retry: false });
  const run = useMutation({
    mutationFn: async () => {
      const { job_id } = await api<{ job_id: number }>(`/models/${enc}/monitor`, { method: "POST" });
      for (let i = 0; i < 120; i++) {
        const j = await api<{ status: string; error?: string }>(`/jobs/${job_id}`);
        if (j.status === "done") return;
        if (j.status === "failed" || j.status === "cancelled") throw new ApiError(0, j.error || `job ${j.status}`);
        await new Promise((r) => setTimeout(r, 1000));
      }
    },
    onSettled: () => { qc.invalidateQueries({ queryKey: ["monitoring", name] }); qc.invalidateQueries({ queryKey: ["alerts"] }); },
  });
  if (!production) return <Notice tone="info">Live monitoring covers the serving version only, and nothing is serving yet.</Notice>;
  if (mon.isPending) return <Spinner />;
  if (mon.isError) return <Notice>{(mon.error as ApiError).message}</Notice>;
  const m = mon.data;
  const r = m.latest_run;
  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-3">
        <Stat label="Predictions logged" value={num(m.logged)} note={`Kept for ${m.retention_days} days`} />
        <Stat label="With known outcomes" value={num(m.actuals)} note="Record outcomes on the Predict page" />
        <Stat label="Open alerts" value={num(m.open_alerts)} />
      </div>
      <Card title="Latest check" action={<Button variant="ghost" onClick={() => run.mutate()} busy={run.isPending}>Check now</Button>}>
        {run.isError && <div className="mb-3"><Notice>{(run.error as ApiError).message}</Notice></div>}
        {!r ? <p className="text-sm text-muted">The monitor has not run yet.</p> : r.status === "insufficient_data" ? (
          <Notice tone="info">{r.report.message ?? "Not enough predictions logged yet."}</Notice>
        ) : (
          <div className="space-y-4">
            <p className="text-sm">{r.drift ? "❌ Inputs look different from the training data." : "✅ Inputs look like the training data."} <span className="text-muted">(checked {r.ran_at.slice(0, 16).replace("T", " ")})</span></p>
            {r.report.performance?.message && <p className="text-sm">{r.report.performance.message}</p>}
            {r.report.features && r.report.features.length > 0 && (
              <>
                <Table head={["Column", "Drift (PSI)", "Level", "Missing now", "Missing in training"]}>
                  {r.report.features.map((f) => (
                    <tr key={f.feature}><Td className="font-medium">{f.feature}</Td><Td>{num(f.psi)}</Td><Td><Badge tone={levelTone[f.level as keyof typeof levelTone] ?? "neutral"}>{f.level}</Badge></Td><Td>{num(f.missing_rate)}</Td><Td>{num(f.reference_missing_rate)}</Td></tr>
                  ))}
                </Table>
                <p className="text-xs text-muted">PSI below 0.10 is stable, 0.10 to 0.25 is a warning, above 0.25 is drift.</p>
              </>
            )}
          </div>
        )}
      </Card>
      <Card title="Alerts"><AlertList path={`/models/${enc}/alerts`} name={name} admin={admin} /></Card>
    </div>
  );
}
