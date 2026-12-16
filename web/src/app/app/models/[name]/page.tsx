"use client";

import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { ArrowLeft } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { Badge, PageHeader, Spinner } from "@/components/ui";
import { api, ModelVersion } from "@/lib/api";
import { useMe } from "@/lib/session";
import Experiments from "./Experiments";
import Monitoring from "./Monitoring";
import Performance from "./Performance";
import Versions from "./Versions";

const tabs = ["Performance", "Experiments", "Versions", "Monitoring"] as const;

export default function ModelDetail() {
  const params = useParams<{ name: string }>();
  const name = decodeURIComponent(params.name);
  const me = useMe();
  const admin = me.data?.role === "owner" || me.data?.role === "admin";
  const [tab, setTab] = useState<(typeof tabs)[number]>("Performance");
  const versions = useQuery({ queryKey: ["versions", name], queryFn: () => api<{ versions: ModelVersion[] }>(`/models/${encodeURIComponent(name)}/versions`) });
  const prod = versions.data?.versions.find((v) => v.status === "production");
  return (
    <>
      <Link href="/app/models" className="mb-3 inline-flex items-center gap-1 text-sm text-muted hover:text-ink"><ArrowLeft className="h-4 w-4" /> Models</Link>
      <PageHeader title={name} sub={versions.data?.versions[0] ? `Predicts ${versions.data.versions[0].target} · ${versions.data.versions[0].task_type}` : undefined} action={prod ? <Badge tone="ok">v{prod.version} serving</Badge> : <Badge>nothing serving</Badge>} />
      <div role="tablist" className="mb-6 flex gap-1 border-b border-line">
        {tabs.map((t) => (
          <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)} className={clsx("-mb-px border-b-2 px-4 py-2 text-sm", tab === t ? "border-brand font-medium text-brand" : "border-transparent text-muted hover:text-ink")}>{t}</button>
        ))}
      </div>
      {versions.isPending ? <Spinner /> : versions.isError ? (
        <p className="text-sm text-muted">This model was not found.</p>
      ) : tab === "Performance" ? (
        <Performance versions={versions.data.versions} />
      ) : tab === "Experiments" ? (
        <Experiments version={prod ?? versions.data.versions[0]} />
      ) : tab === "Versions" ? (
        <Versions name={name} versions={versions.data.versions} admin={admin} />
      ) : (
        <Monitoring name={name} production={prod} admin={admin} />
      )}
    </>
  );
}
