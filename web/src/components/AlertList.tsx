"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { Badge, Button, Empty, Notice, Spinner } from "./ui";
import { api, ApiError } from "@/lib/api";

export type Alert = { alert_id: number; model_name?: string; severity: string; status: string; message: string };

/** Alerts for one model (`/models/{name}/alerts`) or every model (`/alerts`). Acknowledging only
 *  marks an alert as seen; nothing is retrained or replaced automatically. */
export default function AlertList({ path, name, admin }: { path: string; name?: string; admin: boolean }) {
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["alerts", path], queryFn: () => api<{ alerts: Alert[] }>(path) });
  const ack = useMutation({
    mutationFn: (a: Alert) => api(`/models/${encodeURIComponent(a.model_name ?? name!)}/alerts/${a.alert_id}/acknowledge`, { method: "POST" }),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["alerts"] }); qc.invalidateQueries({ queryKey: ["monitoring"] }); },
  });
  if (q.isPending) return <Spinner />;
  if (q.isError) return <Notice>{(q.error as ApiError).message}</Notice>;
  if (!q.data.alerts.length) return <Empty title="No open alerts" />;
  return (
    <div className="space-y-3">
      {ack.isError && <Notice>{(ack.error as ApiError).message}</Notice>}
      <ul className="divide-y divide-line">
        {q.data.alerts.map((a) => (
          <li key={a.alert_id} className="flex items-center justify-between gap-4 py-3 text-sm">
            <div>
              <Badge tone={a.severity === "critical" ? "bad" : "warn"}>{a.severity}</Badge>{" "}
              {a.model_name && !name && <Link className="font-medium text-brand" href={`/app/models/${encodeURIComponent(a.model_name)}`}>{a.model_name}: </Link>}
              {a.message} <span className="text-muted">({a.status})</span>
            </div>
            {admin && a.status === "open" && <Button variant="ghost" onClick={() => ack.mutate(a)} busy={ack.isPending && ack.variables?.alert_id === a.alert_id}>Acknowledge</Button>}
          </li>
        ))}
      </ul>
      <p className="text-xs text-muted">Acknowledging only marks an alert as seen. It clears itself when the problem goes away. Nothing is retrained or replaced automatically.</p>
    </div>
  );
}
