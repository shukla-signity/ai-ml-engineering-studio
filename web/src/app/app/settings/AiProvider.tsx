"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Badge, Button, Card, Field, Input, Notice, Select, Spinner, Table, Td } from "@/components/ui";
import { api, ApiError } from "@/lib/api";
import { AI_ERROR_HELP } from "@/lib/format";

const FEATURE = "intent";
type Provider = { id: string; label: string; needs_key: boolean; note: string };
type Info = { providers: Provider[]; encryption_ready: boolean; platform_ai: "available" | "blocked" | "none" };
type Cred = { credential_id: string; provider: string; provider_label: string; label: string; key_hint: string | null; status: string; last_tested_at: string | null; last_error_code: string | null };
type Active = { intent: { provider: string; model: string; status: string; source: "tenant" | "platform" } | null };
type TestResult = { ok: boolean; seconds?: number; note?: string; error_code?: string; message?: string; retry_after?: number };

const msg = (e: unknown) => (e instanceof ApiError ? e.message : "That did not work.");

export default function AiProvider({ admin }: { admin: boolean }) {
  const info = useQuery({ queryKey: ["llm-providers"], queryFn: () => api<Info>("/llm/providers") });
  const active = useQuery({ queryKey: ["llm-active"], queryFn: () => api<Active>("/llm/active") });
  if (info.isPending || active.isPending) return <Card title="AI provider"><Spinner /></Card>;
  const a = active.data?.intent;
  const i = info.data!;
  return (
    <Card title="AI provider">
      <p className="mb-4 text-sm text-muted">Optional. An AI provider turns a plain-language request into a prediction task. It sees column names and summary statistics, never your rows, and it only proposes: you confirm before anything is trained. Without one, the guided Train form still works.</p>
      {!a ? (
        i.platform_ai === "blocked"
          ? <Notice tone="info">AI is turned off for your workspace by the platform. Add your own key below to use it.</Notice>
          : <Notice tone="info">No AI provider is set up for this workspace.</Notice>
      ) : a.status !== "active" ? (
        <Notice>{a.provider} / {a.model} is {a.status}: an admin needs to replace its key.</Notice>
      ) : (
        <Notice tone="ok">In use: <b>{a.provider}</b> / <code>{a.model}</code> ({a.source === "platform" ? "provided by the platform" : "your own key"})</Notice>
      )}
      {!admin ? <p className="mt-4 text-xs text-muted">Only an owner or admin can change these settings.</p> : !i.encryption_ready ? (
        <div className="mt-4"><Notice>This server has no encryption key for stored API keys (STUDIO_SECRETS_KEY), so provider keys cannot be saved yet. The operator can run <code>python -m studio.admin setup-secrets</code> and restart the API.</Notice></div>
      ) : <Admin providers={i.providers} active={a ?? null} />}
    </Card>
  );
}

function Admin({ providers, active }: { providers: Provider[]; active: Active["intent"] }) {
  const qc = useQueryClient();
  const creds = useQuery({ queryKey: ["llm-creds"], queryFn: () => api<Cred[]>("/llm/credentials") });
  const audit = useQuery({ queryKey: ["llm-audit"], queryFn: () => api<{ at: string; actor: string; action: string; provider: string | null; model: string | null }[]>("/llm/audit") });
  const refresh = () => ["llm-creds", "llm-active", "llm-audit", "llm-providers"].forEach((k) => qc.invalidateQueries({ queryKey: [k] }));
  const byId = Object.fromEntries(providers.map((p) => [p.id, p]));

  const [pid, setPid] = useState(providers[0]?.id ?? "");
  const [apiKey, setApiKey] = useState("");
  const [label, setLabel] = useState("");
  const add = useMutation({
    mutationFn: () => api("/llm/credentials", { json: { provider: pid, label, ...(byId[pid]?.needs_key ? { api_key: apiKey } : {}) } }),
    onSuccess: () => { setApiKey(""); setLabel(""); refresh(); },
  });
  const remove = useMutation({ mutationFn: (id: string) => api(`/llm/credentials/${id}`, { method: "DELETE" }), onSuccess: refresh });
  const rotate = useMutation({ mutationFn: (v: { id: string; key: string }) => api(`/llm/credentials/${v.id}`, { method: "PUT", json: { api_key: v.key } }), onSuccess: refresh });

  const [pick, setPick] = useState("");
  const cid = pick || creds.data?.[0]?.credential_id || "";
  const [models, setModels] = useState<string[]>([]);
  const [model, setModel] = useState("");
  const [fbId, setFbId] = useState("");
  const [fbModel, setFbModel] = useState("");
  const load = useMutation({ mutationFn: () => api<{ models: string[] }>(`/llm/credentials/${cid}/models`), onSuccess: (r) => setModels(r.models) });
  const test = useMutation({ mutationFn: () => api<TestResult>(`/llm/credentials/${cid}/test`, { json: { model } }) });
  const activate = useMutation({
    mutationFn: () => api(`/llm/active/${FEATURE}`, { method: "PUT", json: { credential_id: cid, model, fallbacks: fbId && fbModel.trim() ? [{ credential_id: fbId, model: fbModel.trim() }] : [] } }),
    onSuccess: refresh,
  });
  const off = useMutation({ mutationFn: () => api(`/llm/active/${FEATURE}`, { method: "DELETE" }), onSuccess: refresh });
  const t = test.data;
  return (
    <div className="mt-6 space-y-8">
      <section>
        <h3 className="mb-3 text-sm font-semibold">1. Provider keys</h3>
        {creds.data?.map((c) => <CredRow key={c.credential_id} c={c} needsKey={!!byId[c.provider]?.needs_key} onRotate={(key) => rotate.mutate({ id: c.credential_id, key })} onRemove={() => confirm("Remove this key?") && remove.mutate(c.credential_id)} />)}
        {(rotate.isError || remove.isError) && <Notice>{msg(rotate.error ?? remove.error)}</Notice>}
        <form className="mt-4 grid max-w-2xl gap-3 sm:grid-cols-2" onSubmit={(e) => { e.preventDefault(); add.mutate(); }}>
          <Field label="Provider" hint={byId[pid]?.note}><Select value={pid} onChange={(e) => setPid(e.target.value)}>{providers.map((p) => <option key={p.id} value={p.id}>{p.label}</option>)}</Select></Field>
          <Field label="Label (optional)"><Input maxLength={100} value={label} onChange={(e) => setLabel(e.target.value)} /></Field>
          {byId[pid]?.needs_key && <Field label="API key"><Input type="password" autoComplete="off" required value={apiKey} onChange={(e) => setApiKey(e.target.value)} /></Field>}
          <div className="flex items-end"><Button type="submit" busy={add.isPending}>Save key</Button></div>
        </form>
        {add.isError && <div className="mt-3"><Notice>{msg(add.error)}</Notice></div>}
      </section>

      {creds.data && creds.data.length > 0 && (
        <section className="max-w-2xl space-y-4">
          <h3 className="text-sm font-semibold">2. Choose and test a model</h3>
          <Field label="Key to use"><Select value={cid} onChange={(e) => { setPick(e.target.value); setModels([]); }}>{creds.data.map((c) => <option key={c.credential_id} value={c.credential_id}>{c.provider_label} {c.label} {c.key_hint ? `(…${c.key_hint})` : ""}</option>)}</Select></Field>
          <div className="flex items-end gap-3">
            <div className="flex-1"><Field label="Model"><Input list="llm-models" value={model} onChange={(e) => setModel(e.target.value)} placeholder="Load the list, or type a model id" /><datalist id="llm-models">{models.map((m) => <option key={m} value={m} />)}</datalist></Field></div>
            <Button variant="ghost" onClick={() => load.mutate()} busy={load.isPending}>Load models</Button>
          </div>
          {load.isError && <Notice>{msg(load.error)}</Notice>}
          <Button variant="ghost" onClick={() => test.mutate()} busy={test.isPending} disabled={!model.trim()}>Test connection</Button>
          {test.isError && <Notice>{msg(test.error)}</Notice>}
          {t && (t.ok ? <Notice tone="ok">Connected in {t.seconds}s. The model returned structured output. {t.note}</Notice> : <Notice>{(t.error_code && AI_ERROR_HELP[t.error_code]) || t.message}{t.retry_after ? ` Retry after ${t.retry_after}s.` : ""}</Notice>)}

          <h3 className="pt-2 text-sm font-semibold">3. Switch it on</h3>
          <div className="grid gap-3 sm:grid-cols-2">
            <Field label="Fallback key (optional)" hint="Used only when the provider is unavailable, slow or rate limiting, never when a key is rejected."><Select value={fbId} onChange={(e) => setFbId(e.target.value)}><option value="">none</option>{creds.data.filter((c) => c.credential_id !== cid).map((c) => <option key={c.credential_id} value={c.credential_id}>{c.provider_label} {c.label}</option>)}</Select></Field>
            {fbId && <Field label="Fallback model id"><Input value={fbModel} onChange={(e) => setFbModel(e.target.value)} /></Field>}
          </div>
          {activate.isError && <Notice>{msg(activate.error)}</Notice>}
          {activate.isSuccess && <Notice tone="ok">Activated. The model passed its test first.</Notice>}
          <div className="flex gap-3">
            <Button onClick={() => activate.mutate()} busy={activate.isPending} disabled={!model.trim()}>Save and activate</Button>
            {active?.source === "tenant" && <Button variant="ghost" onClick={() => off.mutate()} busy={off.isPending}>Switch AI provider off</Button>}
          </div>
        </section>
      )}

      {audit.data && audit.data.length > 0 && (
        <details className="text-sm"><summary className="cursor-pointer font-semibold">History</summary>
          <div className="mt-3"><Table head={["When", "Who", "Action", "Provider", "Model"]}>{audit.data.map((a, i) => <tr key={i}><Td>{a.at.slice(0, 19).replace("T", " ")}</Td><Td>{a.actor}</Td><Td>{a.action}</Td><Td>{a.provider}</Td><Td>{a.model}</Td></tr>)}</Table></div>
        </details>
      )}
    </div>
  );
}

function CredRow({ c, needsKey, onRotate, onRemove }: { c: Cred; needsKey: boolean; onRotate: (k: string) => void; onRemove: () => void }) {
  const [key, setKey] = useState("");
  return (
    <div className="mb-3 rounded-lg border border-line p-3 text-sm">
      <div className="flex items-center justify-between gap-3">
        <div><b>{c.provider_label}</b> {c.label} <Badge tone={c.status === "active" ? "ok" : "bad"}>{c.status}</Badge>
          <div className="text-xs text-muted">{c.key_hint ? `saved …${c.key_hint}` : "no key needed"} · last tested {c.last_tested_at ? c.last_tested_at.slice(0, 16).replace("T", " ") : "never"}</div>
          {c.last_error_code && <div className="text-xs text-warn">{AI_ERROR_HELP[c.last_error_code] ?? c.last_error_code}</div>}
        </div>
        <Button variant="ghost" onClick={onRemove}>Remove</Button>
      </div>
      {needsKey && (
        <form className="mt-3 flex gap-2" onSubmit={(e) => { e.preventDefault(); if (key) { onRotate(key); setKey(""); } }}>
          <Input type="password" autoComplete="off" aria-label="New API key" placeholder="New API key" value={key} onChange={(e) => setKey(e.target.value)} /><Button type="submit" variant="ghost">Replace key</Button>
        </form>
      )}
    </div>
  );
}
