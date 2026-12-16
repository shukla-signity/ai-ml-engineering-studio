"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Badge, Button, Card, Field, Input, Notice, PageHeader, Select, Spinner, Table, Td } from "@/components/ui";
import { api, ApiError, InviteRow, UserRow } from "@/lib/api";
import { useMe } from "@/lib/session";
import AiProvider from "./AiProvider";
import ApiKeys from "./ApiKeys";

export default function SettingsPage() {
  const me = useMe();
  const isAdmin = me.data?.role === "owner" || me.data?.role === "admin";
  return (
    <>
      <PageHeader title="Settings" />
      <div className="space-y-6">
        <AiProvider admin={isAdmin} />
        {isAdmin && <People />}
        <ApiKeys />
        <Password />
      </div>
    </>
  );
}

function Password() {
  const [f, setF] = useState({ current_password: "", new_password: "" });
  const m = useMutation({ mutationFn: () => api("/auth/password", { json: f }), onSuccess: () => setF({ current_password: "", new_password: "" }) });
  return (
    <Card title="Change password">
      <form className="max-w-sm space-y-4" onSubmit={(e) => { e.preventDefault(); m.mutate(); }}>
        {m.isError && <Notice>{(m.error as ApiError).message}</Notice>}
        {m.isSuccess && <Notice tone="ok">Password changed. Your other sessions were signed out.</Notice>}
        <Field label="Current password"><Input type="password" autoComplete="current-password" required value={f.current_password} onChange={(e) => setF({ ...f, current_password: e.target.value })} /></Field>
        <Field label="New password" hint="At least 12 characters."><Input type="password" autoComplete="new-password" required minLength={12} value={f.new_password} onChange={(e) => setF({ ...f, new_password: e.target.value })} /></Field>
        <Button type="submit" busy={m.isPending}>Change password</Button>
      </form>
    </Card>
  );
}

function People() {
  const qc = useQueryClient();
  const users = useQuery({ queryKey: ["users"], queryFn: () => api<UserRow[]>("/users") });
  const invites = useQuery({ queryKey: ["invites"], queryFn: () => api<InviteRow[]>("/invites") });
  const [email, setEmail] = useState("");
  const [role, setRole] = useState("member");
  const [link, setLink] = useState<string | null>(null);
  const refresh = () => { qc.invalidateQueries({ queryKey: ["users"] }); qc.invalidateQueries({ queryKey: ["invites"] }); };
  const invite = useMutation({
    mutationFn: () => api<{ link: string }>("/invites", { json: { email, role } }),
    onSuccess: (r) => { setLink(r.link); setEmail(""); refresh(); },
  });
  const cancel = useMutation({ mutationFn: (id: string) => api(`/invites/${id}`, { method: "DELETE" }), onSuccess: refresh });
  const remove = useMutation({ mutationFn: (id: string) => api(`/users/${id}`, { method: "DELETE" }), onSuccess: refresh });
  return (
    <Card title="People">
      <form className="mb-5 flex flex-wrap items-end gap-3" onSubmit={(e) => { e.preventDefault(); setLink(null); invite.mutate(); }}>
        <div className="min-w-56 flex-1"><Field label="Invite by email"><Input type="email" required value={email} onChange={(e) => setEmail(e.target.value)} /></Field></div>
        <div className="w-36"><Field label="Role"><Select value={role} onChange={(e) => setRole(e.target.value)}><option value="member">Member</option><option value="admin">Admin</option></Select></Field></div>
        <Button type="submit" busy={invite.isPending}>Create invite</Button>
      </form>
      {invite.isError && <div className="mb-4"><Notice>{(invite.error as ApiError).message}</Notice></div>}
      {link && (
        <div className="mb-5">
          <Notice tone="info">
            Send this link to the person. It is shown only now and works once.
            <div className="mt-2 select-all break-all rounded bg-surface px-2 py-1 font-mono text-xs text-ink">{link}</div>
          </Notice>
        </div>
      )}
      {users.isPending ? <Spinner /> : (
        <Table head={["Email", "Role", "", ""]}>
          {users.data!.filter((u) => !u.disabled).map((u) => (
            <tr key={u.user_id}>
              <Td className="font-medium">{u.email}</Td>
              <Td><Badge>{u.role}</Badge></Td>
              <Td />
              <Td className="text-right"><Button variant="ghost" onClick={() => confirm(`Remove ${u.email}?`) && remove.mutate(u.user_id)}>Remove</Button></Td>
            </tr>
          ))}
          {(invites.data ?? []).map((i) => (
            <tr key={i.invite_id}>
              <Td className="text-muted">{i.email}</Td>
              <Td><Badge tone="warn">invited</Badge></Td>
              <Td className="text-xs text-muted">{i.resets_password ? "password reset" : "new user"} · expires {new Date(i.expires_at).toLocaleDateString()}</Td>
              <Td className="text-right"><Button variant="ghost" onClick={() => cancel.mutate(i.invite_id)}>Cancel</Button></Td>
            </tr>
          ))}
        </Table>
      )}
      <p className="mt-4 text-xs text-muted">To reset someone's password, invite their email again: the link lets them choose a new one.</p>
    </Card>
  );
}
