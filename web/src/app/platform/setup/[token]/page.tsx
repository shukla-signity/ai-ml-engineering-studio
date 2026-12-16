"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { use, useState } from "react";
import { AuthCard } from "@/components/Shell";
import { Button, Field, Input, Notice } from "@/components/ui";
import { api, ApiError, PlatformMe, setCsrf } from "@/lib/api";

type Start = { email: string; secret: string; otpauth_uri: string };
type Done = PlatformMe & { recovery_codes: string[] };

export default function Setup({ params }: { params: Promise<{ token: string }> }) {
  const { token } = use(params);
  const router = useRouter();
  const qc = useQueryClient();
  const [password, setPassword] = useState("");
  const [code, setCode] = useState("");
  const [start, setStart] = useState<Start | null>(null);
  const [codes, setCodes] = useState<string[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const run = async (fn: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not reach the server.");
    } finally {
      setBusy(false);
    }
  };

  if (codes)
    return (
      <AuthCard title="Save your recovery codes" sub="Each works once if you lose your phone. They are not shown again.">
        <ul className="grid grid-cols-2 gap-2 font-mono text-sm">{codes.map((c) => <li key={c} className="rounded bg-bg px-2 py-1">{c}</li>)}</ul>
        <Button className="mt-5 w-full" onClick={() => router.replace("/platform")}>I have saved them</Button>
      </AuthCard>
    );

  if (start)
    return (
      <AuthCard title="Add the authenticator" sub={`For ${start.email}`}>
        <form
          className="space-y-4"
          onSubmit={(e) => {
            e.preventDefault();
            run(async () => {
              const done = await api<Done>("/platform/auth/setup/confirm", { json: { token, code } });
              setCsrf(done.csrf_token);
              qc.clear(); // the signed-out answer cached on this page must not outlive the sign-in
              setCodes(done.recovery_codes);
            });
          }}
        >
          {error && <Notice>{error}</Notice>}
          <p className="text-sm text-muted">In your authenticator app choose “enter a setup key” and type this key:</p>
          <div className="select-all break-all rounded-lg bg-bg px-3 py-2 font-mono text-sm">{start.secret}</div>
          <Field label="Code from the app"><Input inputMode="numeric" required value={code} onChange={(e) => setCode(e.target.value)} /></Field>
          <Button type="submit" busy={busy} className="w-full">Confirm</Button>
        </form>
      </AuthCard>
    );

  return (
    <AuthCard title="Set up the platform owner" sub="Step 1 of 2: choose a password.">
      <form
        className="space-y-4"
        onSubmit={(e) => {
          e.preventDefault();
          run(async () => setStart(await api<Start>("/platform/auth/setup/start", { json: { token, password } })));
        }}
      >
        {error && <Notice>{error}</Notice>}
        <Field label="Password" hint="At least 12 characters.">
          <Input type="password" autoComplete="new-password" required minLength={12} value={password} onChange={(e) => setPassword(e.target.value)} />
        </Field>
        <Button type="submit" busy={busy} className="w-full">Continue</Button>
      </form>
    </AuthCard>
  );
}
