"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Badge, Button, Card, Field, Input, Notice, PageHeader, Select, Spinner } from "@/components/ui";
import { api, ApiError } from "@/lib/api";

type View = {
  configured: boolean;
  source: string | null;
  secrets_ready: boolean;
  provider?: string;
  model?: string;
  key_hint?: string;
  enabled?: boolean;
  last_test_ok?: boolean | null;
  last_tested_at?: string | null;
  providers: { id: string; label: string; needs_key: boolean; note: string }[];
};
type Test = { ok: boolean; message: string | null; steps: { step: string; ok: boolean }[]; note: string };

export default function AiProvider() {
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["ai-provider"], queryFn: () => api<View>("/platform/ai-provider") });
  const [provider, setProvider] = useState("");
  const [model, setModel] = useState("");
  const [key, setKey] = useState("");
  const [result, setResult] = useState<Test | null>(null);
  const refresh = () => qc.invalidateQueries({ queryKey: ["ai-provider"] });
  const save = useMutation({
    mutationFn: () => api("/platform/ai-provider", { method: "PUT", json: { provider: provider || q.data?.provider, model: model || q.data?.model, api_key: key || null } }),
    onSuccess: () => { setKey(""); setResult(null); refresh(); },
  });
  const test = useMutation({ mutationFn: () => api<Test>("/platform/ai-provider/test", { method: "POST" }), onSuccess: (r) => { setResult(r); refresh(); } });
  const toggle = useMutation({ mutationFn: (enabled: boolean) => api("/platform/ai-provider/enabled", { json: { enabled } }), onSuccess: refresh });
  if (q.isPending) return <Spinner />;
  const v = q.data!;
  const spec = v.providers.find((p) => p.id === (provider || v.provider));
  const err = (save.error ?? test.error ?? toggle.error) as ApiError | null;
  return (
    <>
      <PageHeader title="AI provider" sub="Used by every company that has not added its own key, unless you turn it off for that company. Only column names and statistics are ever sent." />
      {!v.secrets_ready && <div className="mb-4"><Notice>The server has no encryption key yet. Run <code>python -m studio.admin setup-secrets</code> and restart the API.</Notice></div>}
      {err && <div className="mb-4"><Notice>{err.message}</Notice></div>}
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Provider">
          <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); save.mutate(); }}>
            <Field label="Provider">
              <Select required value={provider || v.provider || ""} onChange={(e) => setProvider(e.target.value)}>
                <option value="" disabled>Choose…</option>
                {v.providers.map((p) => <option key={p.id} value={p.id}>{p.label}</option>)}
              </Select>
            </Field>
            <Field label="Model"><Input required value={model || v.model || ""} onChange={(e) => setModel(e.target.value)} /></Field>
            {spec?.needs_key !== false && (
              <Field label="API key" hint={v.key_hint ? `Saved key ends in ${v.key_hint}. Leave empty to keep it.` : "Stored encrypted. Never shown again."}>
                <Input type="password" autoComplete="off" value={key} onChange={(e) => setKey(e.target.value)} />
              </Field>
            )}
            <Button type="submit" busy={save.isPending} disabled={!v.secrets_ready}>Save</Button>
            <p className="text-xs text-muted">Saving switches the provider off until it passes a test.</p>
          </form>
        </Card>
        <Card title="Status">
          {!v.configured ? (
            <p className="text-sm text-muted">{v.source === "environment" ? "Using the server's environment settings." : "Nothing configured. Companies must add their own key."}</p>
          ) : (
            <div className="space-y-4">
              <div className="flex items-center gap-2">
                {v.enabled ? <Badge tone="ok">on</Badge> : <Badge>off</Badge>}
                {v.last_test_ok === true && <Badge tone="ok">test passed</Badge>}
                {v.last_test_ok === false && <Badge tone="bad">test failed</Badge>}
                {v.last_test_ok === null && <Badge tone="warn">not tested</Badge>}
              </div>
              <div className="flex gap-3">
                <Button variant="ghost" busy={test.isPending} onClick={() => test.mutate()}>Run test</Button>
                <Button disabled={!v.enabled && !v.last_test_ok} onClick={() => toggle.mutate(!v.enabled)}>{v.enabled ? "Turn off" : "Turn on"}</Button>
              </div>
              {result && (
                <div className="space-y-1 text-sm">
                  {result.steps.map((s) => <div key={s.step}>{s.ok ? "✓" : "✗"} {s.step}</div>)}
                  {result.message && <Notice>{result.message}</Notice>}
                  <p className="text-xs text-muted">{result.note}</p>
                </div>
              )}
            </div>
          )}
        </Card>
      </div>
    </>
  );
}
