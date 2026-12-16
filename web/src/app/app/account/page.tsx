"use client";

import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { Badge, Button, Card, Field, Input, Notice, PageHeader } from "@/components/ui";
import { api, ApiError, Body } from "@/lib/api";
import { useMe, useSignOut } from "@/lib/session";

export default function AccountPage() {
  const me = useMe();
  const signOut = useSignOut();
  return (
    <>
      <PageHeader title="Your account" />
      <div className="space-y-6">
        <Card title="Signed in as">
          {me.data && (
            <dl className="grid max-w-md grid-cols-[8rem_1fr] gap-y-2 text-sm">
              <dt className="text-muted">Email</dt>
              <dd>{me.data.email}</dd>
              <dt className="text-muted">Role</dt>
              <dd><Badge>{me.data.role}</Badge></dd>
              <dt className="text-muted">Workspace</dt>
              <dd>{me.data.tenant}</dd>
            </dl>
          )}
          <div className="mt-4"><Button variant="ghost" onClick={signOut}>Sign out</Button></div>
        </Card>
        <Password />
      </div>
    </>
  );
}

export function Password() {
  const [f, setF] = useState<Body<"ChangePasswordRequest">>({ current_password: "", new_password: "" });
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
