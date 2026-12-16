"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Badge, Button, Card, Field, Input, Notice, Spinner, Table, Td } from "@/components/ui";
import { api, ApiError } from "@/lib/api";
import { shortDate } from "@/lib/format";

type Key = { key_id: string; email: string; name: string; created_at: string; last_used_at: string | null; expires_at: string | null; revoked: boolean };

export default function ApiKeys() {
  const qc = useQueryClient();
  const keys = useQuery({ queryKey: ["keys"], queryFn: () => api<Key[]>("/keys") });
  const [name, setName] = useState("");
  const [days, setDays] = useState("");
  const [shown, setShown] = useState<string | null>(null);
  const create = useMutation({
    mutationFn: () => api<{ api_key: string }>("/keys", { json: { name, expires_in_days: days ? Number(days) : null } }),
    onSuccess: (r) => { setShown(r.api_key); setName(""); setDays(""); qc.invalidateQueries({ queryKey: ["keys"] }); },
  });
  const revoke = useMutation({ mutationFn: (id: string) => api(`/keys/${id}`, { method: "DELETE" }), onSuccess: () => qc.invalidateQueries({ queryKey: ["keys"] }) });
  return (
    <Card title="API keys">
      <p className="mb-4 text-sm text-muted">For programs that call the API (send <code>Authorization: Bearer …</code>). Treat a key like a password.</p>
      <form className="mb-5 flex flex-wrap items-end gap-3" onSubmit={(e) => { e.preventDefault(); setShown(null); create.mutate(); }}>
        <div className="min-w-48 flex-1"><Field label="Name"><Input required maxLength={100} value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. nightly report" /></Field></div>
        <div className="w-40"><Field label="Expires in (days)"><Input type="number" min={1} max={3650} value={days} onChange={(e) => setDays(e.target.value)} placeholder="never" /></Field></div>
        <Button type="submit" busy={create.isPending}>Create key</Button>
      </form>
      {create.isError && <div className="mb-4"><Notice>{(create.error as ApiError).message}</Notice></div>}
      {shown && <div className="mb-5"><Notice tone="info">Copy this key now. It is shown only once.<div className="mt-2 select-all break-all rounded bg-surface px-2 py-1 font-mono text-xs text-ink">{shown}</div></Notice></div>}
      {keys.isPending ? <Spinner /> : (
        <Table head={["Name", "Owner", "Created", "Last used", "Expires", ""]}>
          {keys.data!.map((k) => (
            <tr key={k.key_id}>
              <Td className="font-medium">{k.name}</Td><Td className="text-muted">{k.email}</Td><Td>{shortDate(k.created_at)}</Td><Td>{k.last_used_at ? shortDate(k.last_used_at) : "never"}</Td><Td>{k.expires_at ? shortDate(k.expires_at) : "never"}</Td>
              <Td className="text-right">{k.revoked ? <Badge tone="bad">revoked</Badge> : <Button variant="ghost" onClick={() => confirm(`Revoke "${k.name}"? Programs using it stop working.`) && revoke.mutate(k.key_id)}>Revoke</Button>}</Td>
            </tr>
          ))}
        </Table>
      )}
    </Card>
  );
}
