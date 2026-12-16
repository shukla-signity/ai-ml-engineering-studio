"use client";

import { useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { AuthCard } from "@/components/Shell";
import { Button, Field, Input, Notice } from "@/components/ui";
import { api, ApiError, Me, setCsrf, Body } from "@/lib/api";

export default function Login() {
  const router = useRouter();
  const qc = useQueryClient();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const me = await api<Me>("/auth/login", { json: { email, password } satisfies Body<"LoginRequest"> });
      setCsrf(me.csrf_token ?? null);
      qc.clear();
      router.replace("/app");
    } catch (err) {
      setError(
        err instanceof ApiError && err.status === 429
          ? `Too many attempts. Try again in ${Math.ceil((err.retryAfter ?? 900) / 60)} minutes.`
          : err instanceof ApiError
            ? err.message
            : "Could not reach the server.",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthCard title="Sign in" sub="Use the email your company invited.">
      <form onSubmit={submit} className="space-y-4">
        {error && <Notice>{error}</Notice>}
        <Field label="Email">
          <Input type="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} />
        </Field>
        <Field label="Password">
          <Input type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} />
        </Field>
        <Button type="submit" busy={busy} className="w-full">Sign in</Button>
        <p className="text-xs text-muted">
          Forgot your password? Ask a company admin for a new set-password link.{" "}
          <Link href="/platform/login" className="underline">Platform owner</Link>
        </p>
      </form>
    </AuthCard>
  );
}
