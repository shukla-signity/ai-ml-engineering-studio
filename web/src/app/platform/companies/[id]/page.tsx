"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { use, useState } from "react";
import { Badge, Button, Card, Field, Input, Notice, PageHeader, Spinner, Stat, Table, Td } from "@/components/ui";
import { api, ApiError, bytes, Company } from "@/lib/api";

type Usage = Company & {
  storage_by_kind: { kind: string; bytes: number; objects: number }[];
  jobs_by_status_30d: Record<string, number>;
};

export default function CompanyPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["company", id], queryFn: () => api<Usage>(`/platform/companies/${id}/usage`) });
  const [limits, setLimits] = useState({ max_concurrent_jobs: "", max_queued_jobs: "", max_storage_mb: "" });
  const [ownerEmail, setOwnerEmail] = useState("");
  const [link, setLink] = useState<string | null>(null);
  const refresh = () => { qc.invalidateQueries({ queryKey: ["company", id] }); qc.invalidateQueries({ queryKey: ["companies"] }); };
  const act = useMutation({
    mutationFn: (a: () => Promise<unknown>) => a(),
    onSuccess: refresh,
  });
  const invite = useMutation({
    mutationFn: () => api<{ invite_link: string }>(`/platform/companies/${id}/owner-invite`, { json: { email: ownerEmail } }),
    onSuccess: (r) => { setLink(r.invite_link); refresh(); },
  });
  if (q.isPending) return <Spinner />;
  if (q.isError) return <Notice>{(q.error as ApiError).message}</Notice>;
  const c = q.data;
  const num = (v: string) => (v.trim() === "" ? undefined : Number(v));
  return (
    <>
      <Link href="/platform" className="text-sm text-muted">← Companies</Link>
      <PageHeader
        title={c.name}
        sub={`${c.id} · created ${new Date(c.created_at).toLocaleDateString()}`}
        action={
          c.suspended ? (
            <Button onClick={() => act.mutate(() => api(`/platform/companies/${id}/reactivate`, { method: "POST" }))}>Reactivate</Button>
          ) : (
            <Button variant="danger" onClick={() => confirm(`Suspend ${c.name}? Its users are locked out until you reactivate.`) && act.mutate(() => api(`/platform/companies/${id}/suspend`, { method: "POST" }))}>Suspend</Button>
          )
        }
      />
      {act.isError && <div className="mb-4"><Notice>{(act.error as ApiError).message}</Notice></div>}
      <div className="grid gap-4 sm:grid-cols-4">
        <Stat label="Users" value={c.users} />
        <Stat label="Datasets" value={c.datasets} />
        <Stat label="Models" value={c.models} />
        <Stat label="Storage" value={bytes(c.storage_bytes)} note={c.max_storage_bytes ? `of ${bytes(c.max_storage_bytes)}` : "no limit"} />
      </div>
      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <Card title="Jobs, last 30 days">
          <Table head={["Status", "Count"]}>
            {Object.entries(c.jobs_by_status_30d).map(([s, n]) => <tr key={s}><Td>{s}</Td><Td>{n}</Td></tr>)}
          </Table>
          {Object.keys(c.jobs_by_status_30d).length === 0 && <p className="text-sm text-muted">No jobs.</p>}
        </Card>
        <Card title="AI calls, last 30 days">
          <div className="space-y-2 text-sm">
            <div className="flex justify-between"><span>Platform provider</span><b>{c.ai_calls_platform_30d}</b></div>
            <div className="flex justify-between"><span>Company's own key</span><b>{c.ai_calls_own_30d}</b></div>
          </div>
          <div className="mt-4 flex items-center justify-between border-t border-line pt-4">
            <div>
              <div className="text-sm font-medium">Platform provider allowed</div>
              <div className="text-xs text-muted">A company's own key always works.</div>
            </div>
            <Button variant="ghost" onClick={() => act.mutate(() => api(`/platform/companies/${id}/ai`, { method: "PATCH", json: { platform_key_allowed: !c.platform_ai_allowed } }))}>
              {c.platform_ai_allowed ? <Badge tone="ok">on · turn off</Badge> : <Badge tone="bad">off · turn on</Badge>}
            </Button>
          </div>
        </Card>
        <Card title="Limits">
          <form
            className="space-y-3"
            onSubmit={(e) => {
              e.preventDefault();
              const mb = num(limits.max_storage_mb);
              const body = {
                ...(num(limits.max_concurrent_jobs) !== undefined && { max_concurrent_jobs: num(limits.max_concurrent_jobs) }),
                ...(num(limits.max_queued_jobs) !== undefined && { max_queued_jobs: num(limits.max_queued_jobs) }),
                ...(mb !== undefined && { max_storage_bytes: Math.round(mb * 1048576) }),
              };
              act.mutate(() => api(`/platform/companies/${id}`, { method: "PATCH", json: body }));
            }}
          >
            <p className="text-xs text-muted">Now: {c.max_concurrent_jobs ?? "no limit"} at once, {c.max_queued_jobs ?? "no limit"} queued, {c.max_storage_bytes ? bytes(c.max_storage_bytes) : "no storage limit"}. Leave a box empty to keep it.</p>
            <div className="grid grid-cols-3 gap-3">
              <Field label="Jobs at once"><Input type="number" min={1} value={limits.max_concurrent_jobs} onChange={(e) => setLimits({ ...limits, max_concurrent_jobs: e.target.value })} /></Field>
              <Field label="Jobs queued"><Input type="number" min={1} value={limits.max_queued_jobs} onChange={(e) => setLimits({ ...limits, max_queued_jobs: e.target.value })} /></Field>
              <Field label="Storage (MB)"><Input type="number" min={1} value={limits.max_storage_mb} onChange={(e) => setLimits({ ...limits, max_storage_mb: e.target.value })} /></Field>
            </div>
            <Button type="submit" variant="ghost">Save limits</Button>
          </form>
        </Card>
        {!c.has_users && (
          <Card title="First owner">
            <p className="mb-3 text-sm text-muted">No one has joined yet. You can issue a new invite link for the owner.</p>
            <form className="flex gap-3" onSubmit={(e) => { e.preventDefault(); setLink(null); invite.mutate(); }}>
              <Input type="email" required placeholder="owner@company.com" value={ownerEmail} onChange={(e) => setOwnerEmail(e.target.value)} />
              <Button type="submit" busy={invite.isPending}>Invite</Button>
            </form>
            {invite.isError && <div className="mt-3"><Notice>{(invite.error as ApiError).message}</Notice></div>}
            {link && <div className="mt-3 select-all break-all rounded bg-bg px-2 py-1 font-mono text-xs">{link}</div>}
          </Card>
        )}
      </div>
      {c.has_users && <p className="mt-6 text-xs text-muted">If this company's only owner is locked out, the server operator recovers them with <code>python -m studio.admin password-link &lt;email&gt;</code>. It cannot be done from this console.</p>}
    </>
  );
}
