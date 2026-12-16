"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import AlertList from "@/components/AlertList";
import { Badge, Card, Empty, PageHeader, Spinner, Table, Td } from "@/components/ui";
import { api, ModelSummary } from "@/lib/api";
import { useMe } from "@/lib/session";

export default function Monitoring() {
  const me = useMe();
  const admin = me.data?.role === "owner" || me.data?.role === "admin";
  const models = useQuery({ queryKey: ["models"], queryFn: () => api<{ models: ModelSummary[] }>("/models") });
  return (
    <>
      <PageHeader title="Monitoring" sub="Alerts only inform. Nothing is retrained or replaced without a person." />
      <div className="space-y-6">
        <Card title="Open alerts, all models"><AlertList path="/alerts" admin={admin} /></Card>
        <Card title="Serving models">
          {models.isPending ? <Spinner /> : models.data!.models.filter((m) => m.production_version).length === 0 ? <Empty title="No model is serving yet" /> : (
            <Table head={["Model", "Version", ""]}>
              {models.data!.models.filter((m) => m.production_version).map((m) => (
                <tr key={m.name}><Td className="font-medium">{m.name}</Td><Td><Badge tone="ok">v{m.production_version}</Badge></Td><Td className="text-right"><Link className="text-brand" href={`/app/models/${encodeURIComponent(m.name)}`}>Open →</Link></Td></tr>
              ))}
            </Table>
          )}
        </Card>
      </div>
    </>
  );
}
