"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { AuthCard } from "@/components/Shell";
import { Button, Field, Input, Notice } from "@/components/ui";
import { api, ApiError, PlatformMe, setCsrf, Body } from "@/lib/api";

export default function PlatformLogin() {
  const router = useRouter();
  const qc = useQueryClient();
  const [f, setF] = useState({ email: "", password: "", code: "" });
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const set = (k: keyof typeof f) => (e: React.ChangeEvent<HTMLInputElement>) => setF({ ...f, [k]: e.target.value });

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const me = await api<PlatformMe>("/platform/auth/login", { json: f satisfies Body<"PlatformLoginRequest"> });
      setCsrf(me.csrf_token);
      qc.clear();
      router.replace("/platform");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not reach the server.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthCard title="Platform owner" sub="Password and the code from your authenticator app.">
      <form onSubmit={submit} className="space-y-4">
        {error && <Notice>{error}</Notice>}
        <Field label="Email"><Input type="email" autoComplete="username" required value={f.email} onChange={set("email")} /></Field>
        <Field label="Password"><Input type="password" autoComplete="current-password" required value={f.password} onChange={set("password")} /></Field>
        <Field label="Code" hint="6 digits, or one of your recovery codes.">
          <Input inputMode="numeric" autoComplete="one-time-code" required value={f.code} onChange={set("code")} />
        </Field>
        <Button type="submit" busy={busy} className="w-full">Sign in</Button>
      </form>
    </AuthCard>
  );
}
