"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";
import { Badge, Button, Card, Empty, Field, Input, Notice, PageHeader, Spinner, Stat, Table, Td } from "@/components/ui";
import { api, ApiError, bytes, Company } from "@/lib/api";

export default function Companies() {
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["companies"], queryFn: () => api<{ companies: Company[] }>("/platform/companies") });
  const [open, setOpen] = useState(false);
  const [f, setF] = useState({ id: "", name: "", owner_email: "" });
  const [link, setLink] = useState<string | null>(null);
  const create = useMutation({
    mutationFn: () => api<{ invite_link: string }>("/platform/companies", { json: f }),
    onSuccess: (r) => { setLink(r.invite_link); setF({ id: "", name: "", owner_email: "" }); qc.invalidateQueries({ queryKey: ["companies"] }); },
  });
  const list = q.data?.companies ?? [];
  const sum = (k: keyof Company) => list.reduce((n, c) => n + (Number(c[k]) || 0), 0);
  return (
    <>
      <PageHeader
        title="Companies"
        sub="Settings and counts only. Company data is never shown here."
        action={<Button onClick={() => { setOpen(!open); setLink(null); }}>{open ? "Close" : "New company"}</Button>}
      />
      {open && (
        <Card title="Invite a company" className="mb-6">
          <form className="grid gap-4 sm:grid-cols-3" onSubmit={(e) => { e.preventDefault(); setLink(null); create.mutate(); }}>
            <Field label="Short id" hint="lower-case letters, digits, dashes"><Input required value={f.id} onChange={(e) => setF({ ...f, id: e.target.value })} /></Field>
            <Field label="Name"><Input value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></Field>
            <Field label="Owner's email"><Input type="email" required value={f.owner_email} onChange={(e) => setF({ ...f, owner_email: e.target.value })} /></Field>
            <div className="sm:col-span-3"><Button type="submit" busy={create.isPending}>Create and get invite link</Button></div>
          </form>
          {create.isError && <div className="mt-4"><Notice>{(create.error as ApiError).message}</Notice></div>}
          {link && (
            <div className="mt-4">
              <Notice tone="info">
                Send this link to the company's owner. It is shown only now.
                <div className="mt-2 select-all break-all rounded bg-surface px-2 py-1 font-mono text-xs text-ink">{link}</div>
              </Notice>
            </div>
          )}
        </Card>
      )}
      <div className="mb-6 grid gap-4 sm:grid-cols-4">
        <Stat label="Companies" value={list.length} />
        <Stat label="Users" value={sum("users")} />
        <Stat label="Storage" value={bytes(sum("storage_bytes"))} />
        <Stat label="Failed jobs (30 d)" value={sum("jobs_failed_30d")} />
      </div>
      <Card>
        {q.isPending ? <Spinner /> : list.length === 0 ? <Empty title="No companies yet">Create the first one.</Empty> : (
          <Table head={["Company", "Status", "Users", "Datasets", "Models", "Jobs 30 d", "Storage", "AI calls 30 d"]}>
            {list.map((c) => (
              <tr key={c.id}>
                <Td><Link className="font-medium text-brand" href={`/platform/companies/${c.id}`}>{c.name}</Link><div className="text-xs text-muted">{c.id}</div></Td>
                <Td>
                  {c.suspended ? <Badge tone="bad">suspended</Badge> : !c.has_users ? <Badge tone="warn">awaiting owner</Badge> : <Badge tone="ok">active</Badge>}
                </Td>
                <Td>{c.users}</Td>
                <Td>{c.datasets}</Td>
                <Td>{c.models}</Td>
                <Td>{c.jobs_30d}{c.jobs_failed_30d > 0 && <span className="text-bad"> ({c.jobs_failed_30d} failed)</span>}</Td>
                <Td>{bytes(c.storage_bytes)}{c.max_storage_bytes ? <span className="text-muted"> / {bytes(c.max_storage_bytes)}</span> : null}</Td>
                <Td>{c.ai_calls_platform_30d + c.ai_calls_own_30d}</Td>
              </tr>
            ))}
          </Table>
        )}
      </Card>
    </>
  );
}
