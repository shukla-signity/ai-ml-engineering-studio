"use client";

import { useQuery } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { use, useState } from "react";
import { AuthCard } from "@/components/Shell";
import { Button, Field, Input, Notice, Spinner } from "@/components/ui";
import { api, ApiError, Me, setCsrf } from "@/lib/api";

type Info = { email: string; role: string; workspace: string; resets_password: boolean };

export default function Invite({ params }: { params: Promise<{ token: string }> }) {
  const { token } = use(params);
  const router = useRouter();
  const info = useQuery({ queryKey: ["invite", token], queryFn: () => api<Info>(`/auth/invites/${token}`) });
  const [password, setPassword] = useState("");
  const [again, setAgain] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (password !== again) return setError("The two passwords are different.");
    setBusy(true);
    setError(null);
    try {
      const me = await api<Me>("/auth/invites/accept", { json: { token, password } });
      setCsrf(me.csrf_token ?? null);
      router.replace("/app");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not reach the server.");
    } finally {
      setBusy(false);
    }
  }

  if (info.isPending) return <AuthCard title="Invitation"><Spinner /></AuthCard>;
  if (info.isError)
    return (
      <AuthCard title="This link doesn't work">
        <Notice>It was already used, cancelled, or has expired. Ask your admin for a new one.</Notice>
      </AuthCard>
    );
  const i = info.data;
  return (
    <AuthCard
      title={i.resets_password ? "Set a new password" : `Join ${i.workspace}`}
      sub={`${i.email} · ${i.role}`}
    >
      <form onSubmit={submit} className="space-y-4">
        {error && <Notice>{error}</Notice>}
        <Field label="Password" hint="At least 12 characters. A short phrase of a few words works well.">
          <Input type="password" autoComplete="new-password" required minLength={12} value={password} onChange={(e) => setPassword(e.target.value)} />
        </Field>
        <Field label="Repeat password">
          <Input type="password" autoComplete="new-password" required value={again} onChange={(e) => setAgain(e.target.value)} />
        </Field>
        <Button type="submit" busy={busy} className="w-full">Save and continue</Button>
      </form>
    </AuthCard>
  );
}
