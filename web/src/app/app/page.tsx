"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { Badge, Card, Empty, PageHeader, Spinner, Stat } from "@/components/ui";
import AlertList from "@/components/AlertList";
import { api, Dataset, ModelSummary } from "@/lib/api";
import { useMe } from "@/lib/session";

export default function Overview() {
  const me = useMe();
  const admin = me.data?.role === "owner" || me.data?.role === "admin";
  const ds = useQuery({ queryKey: ["datasets"], queryFn: () => api<{ datasets: Dataset[] }>("/datasets") });
  const models = useQuery({ queryKey: ["models"], queryFn: () => api<{ models: ModelSummary[] }>("/models") });
  if (ds.isPending || models.isPending) return <Spinner />;
  const d = ds.data?.datasets ?? [];
  const m = models.data?.models ?? [];
  const live = m.filter((x) => x.production_version !== null);
  return (
    <>
      <PageHeader title={`Welcome${me.data ? `, ${me.data.email.split("@")[0]}` : ""}`} sub="Upload data, train a model, then predict." />
      <div className="grid gap-4 sm:grid-cols-3">
        <Stat label="Datasets" value={d.length} />
        <Stat label="Models" value={m.length} note={`${live.length} serving predictions`} />
        <Stat label="Needs a decision" value={m.reduce((n, x) => n + x.candidates, 0)} note="new versions waiting to be promoted" />
      </div>
      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <Card title="Recent datasets" action={<Link href="/app/datasets" className="text-sm text-brand">All</Link>}>
          {d.length === 0 ? (
            <Empty title="No data yet">Start by <Link className="text-brand" href="/app/datasets">uploading a CSV</Link>, or <Link className="text-brand" href="/app/goal">describe your goal</Link> in words.</Empty>
          ) : (
            <ul className="divide-y divide-line">
              {d.slice(0, 5).map((x) => (
                <li key={x.dataset_id} className="flex items-center justify-between py-2.5 text-sm">
                  <span className="truncate font-medium">{x.name}</span>
                  <span className="text-muted">{x.rows.toLocaleString()} rows</span>
                </li>
              ))}
            </ul>
          )}
        </Card>
        <Card title="Models" action={<Link href="/app/models" className="text-sm text-brand">All</Link>}>
          {m.length === 0 ? (
            <Empty title="No models yet">Train one from a dataset.</Empty>
          ) : (
            <ul className="divide-y divide-line">
              {m.slice(0, 5).map((x) => (
                <li key={x.name} className="flex items-center justify-between py-2.5 text-sm">
                  <span className="truncate font-medium">{x.name}</span>
                  {x.production_version ? <Badge tone="ok">v{x.production_version} live</Badge> : <Badge tone="warn">not live</Badge>}
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
      <div className="mt-6">
        <Card title="Open alerts" action={<Link href="/app/monitoring" className="text-sm text-brand">Monitoring</Link>}>
          <AlertList path="/alerts" admin={admin} />
        </Card>
      </div>
    </>
  );
}
