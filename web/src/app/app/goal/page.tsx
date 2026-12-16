"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";
import { Badge, Button, Card, Empty, Field, Input, Notice, PageHeader, Select, Spinner } from "@/components/ui";
import { api, ApiError, Dataset, Job } from "@/lib/api";
import { AI_ERROR_HELP, detailText } from "@/lib/format";

type Question = { id: string; text: string; options: string[] };
type Card_ = { summary?: string; rows: { label: string; value: string }[]; assumptions: string[]; data_notes: { title: string; message: string }[]; shared_with_ai: string };
type Intent = {
  intent_id: string;
  dataset_id: string;
  status: "interpreting" | "needs_clarification" | "proposed" | "confirmed" | "unsupported" | "failed" | "cancelled";
  history: { question: string | null; answer: string }[];
  questions: Question[];
  card: Card_ | null;
  reason: string | null;
  error: { code?: string; message?: string } | null;
  provider: string | null;
  model: string | null;
  fallback_used: boolean;
  round: number;
  max_rounds: number;
};
type Active = { intent: { provider: string; model: string; status: string; source: string } | null };

/** The API's error body carries a machine `code`; the shared client keeps only the message, so
 *  map the few codes we know from the message text the API sends alongside them. */
const explain = (e: unknown) => {
  const msg = e instanceof ApiError ? e.message : "That did not work.";
  const code = Object.keys(AI_ERROR_HELP).find((k) => msg.includes(k));
  return code ? `${AI_ERROR_HELP[code]}` : detailText(msg);
};

export default function Goal() {
  const qc = useQueryClient();
  const datasets = useQuery({ queryKey: ["datasets"], queryFn: () => api<{ datasets: Dataset[] }>("/datasets") });
  const active = useQuery({ queryKey: ["llm-active"], queryFn: () => api<Active>("/llm/active") });
  const [dataset, setDataset] = useState("");
  const [text, setText] = useState("");
  const [intentId, setIntentId] = useState<string | null>(null);
  const intent = useQuery({
    queryKey: ["intent", intentId],
    queryFn: () => api<Intent>(`/intents/${intentId}`),
    enabled: !!intentId,
    refetchInterval: (q) => (q.state.data?.status === "interpreting" ? 1500 : false),
  });
  const reset = () => { setIntentId(null); setText(""); };
  const start = useMutation({
    mutationFn: () => api<{ intent_id: string }>(`/datasets/${dataset}/intents`, { json: { text: text.trim() } }),
    onSuccess: (r) => setIntentId(r.intent_id),
  });
  const newest = (datasets.data?.datasets ?? []).filter((d) => d.is_newest);
  const provider = active.data?.intent;
  const v = intent.data;
  const refresh = () => qc.invalidateQueries({ queryKey: ["intent", intentId] });

  return (
    <>
      <PageHeader
        title="Describe your goal"
        sub="Say in your own words what you want to predict. An AI provider reads your request with your column names and summary statistics (never your rows) and proposes a task. You check it and confirm it, and only then is anything trained. The AI never chooses the model: that is decided by testing on data it has not seen."
      />
      {active.isPending ? <Spinner /> : !provider ? (
        <Empty title="No AI provider is set up">{AI_ERROR_HELP.llm_not_configured} <Link className="text-brand" href="/app/train">Use the guided form</Link></Empty>
      ) : provider.status !== "active" ? (
        <Notice>{AI_ERROR_HELP.llm_credential_invalid}</Notice>
      ) : !intentId ? (
        <Card title="What do you want to predict?">
          <form className="max-w-2xl space-y-4" onSubmit={(e) => { e.preventDefault(); start.mutate(); }}>
            {start.isError && <Notice>{explain(start.error)}</Notice>}
            <Field label="Dataset">
              <Select required value={dataset} onChange={(e) => setDataset(e.target.value)}>
                <option value="">Choose…</option>
                {newest.map((d) => <option key={d.dataset_id} value={d.dataset_id}>{d.name} (v{d.version}, {d.rows} rows)</option>)}
              </Select>
            </Field>
            <Field label="Your goal" hint={`AI provider in use: ${provider.provider} / ${provider.model}`}>
              <textarea required minLength={3} maxLength={2000} value={text} onChange={(e) => setText(e.target.value)} placeholder="e.g. Which customers are likely to stop buying in the next 30 days?" className="h-28 w-full rounded-lg border border-line bg-surface p-3 text-sm outline-none focus:border-brand" />
            </Field>
            <Button type="submit" busy={start.isPending} disabled={!dataset || text.trim().length < 3}>Interpret my request</Button>
          </form>
        </Card>
      ) : !v ? <Spinner /> : (
        <div className="max-w-3xl space-y-5">
          {v.history.length > 0 && (
            <Card>
              <ul className="space-y-2 text-sm">
                {v.history.map((h, i) => <li key={i}>{h.question && <div className="font-medium">{h.question}</div>}<blockquote className="border-l-2 border-line pl-3 text-muted">{h.answer}</blockquote></li>)}
              </ul>
            </Card>
          )}
          {v.status === "interpreting" && <Card><div className="flex items-center gap-3 text-sm text-muted"><Spinner /> Reading your request and checking it against your data…</div></Card>}
          {v.status === "needs_clarification" && <Questions intent={v} onDone={refresh} />}
          {(v.status === "proposed" || v.status === "confirmed") && v.card && <Proposal intent={v} onChange={refresh} onReset={reset} />}
          {v.status === "unsupported" && (
            <Card title="This can't be done with your data"><p className="text-sm">{v.reason}</p><p className="mt-2 text-xs text-muted">You can still use the guided <Link className="text-brand" href="/app/train">Train</Link> form to choose the column and kind of prediction yourself.</p></Card>
          )}
          {v.status === "failed" && <Failed intent={v} onRetry={refresh} />}
          {v.status === "cancelled" && <Notice tone="info">This request was cancelled.</Notice>}
          {["needs_clarification", "unsupported", "failed", "cancelled"].includes(v.status) && (
            <Button variant="ghost" onClick={() => { if (v.status !== "cancelled") api(`/intents/${v.intent_id}/cancel`, { method: "POST" }).catch(() => {}); reset(); }}>Start over</Button>
          )}
        </div>
      )}
    </>
  );
}

function Questions({ intent, onDone }: { intent: Intent; onDone: () => void }) {
  const OTHER = "__other";
  const [pick, setPick] = useState<Record<string, string>>({});
  const [typed, setTyped] = useState<Record<string, string>>({});
  const send = useMutation({
    mutationFn: () => {
      const answers = intent.questions
        .map((q) => ({ question_id: q.id, answer: (typed[q.id]?.trim() || (pick[q.id] && pick[q.id] !== OTHER ? pick[q.id] : "")) }))
        .filter((a) => a.answer);
      if (!answers.length) throw new ApiError(0, "Please answer at least one question.");
      return api("/intents/" + intent.intent_id + "/answers", { json: { answers } });
    },
    onSuccess: onDone,
  });
  return (
    <Card title="A few questions">
      <p className="mb-4 text-sm text-muted">The AI proposed something, but these things need your answer first.</p>
      <form className="space-y-5" onSubmit={(e) => { e.preventDefault(); send.mutate(); }}>
        {send.isError && <Notice>{explain(send.error)}</Notice>}
        {intent.questions.map((q) => (
          <fieldset key={q.id} className="space-y-2">
            <legend className="text-sm font-medium">{q.text}</legend>
            {q.options.map((o) => (
              <label key={o} className="flex items-center gap-2 text-sm"><input type="radio" name={q.id} checked={pick[q.id] === o} onChange={() => setPick({ ...pick, [q.id]: o })} />{o}</label>
            ))}
            <Input aria-label={`Your answer to: ${q.text}`} placeholder={q.options.length ? "Something else…" : "Your answer"} maxLength={500} value={typed[q.id] ?? ""} onChange={(e) => setTyped({ ...typed, [q.id]: e.target.value })} />
          </fieldset>
        ))}
        <Button type="submit" busy={send.isPending}>Continue</Button>
      </form>
    </Card>
  );
}

function Proposal({ intent, onChange, onReset }: { intent: Intent; onChange: () => void; onReset: () => void }) {
  const c = intent.card!;
  const [change, setChange] = useState("");
  const confirm = useMutation({ mutationFn: () => api(`/intents/${intent.intent_id}/confirm`, { method: "POST" }), onSuccess: onChange });
  const update = useMutation({ mutationFn: () => api(`/intents/${intent.intent_id}/answers`, { json: { answers: [{ answer: change.trim() }] } }), onSuccess: () => { setChange(""); onChange(); } });
  const cancel = useMutation({ mutationFn: () => api(`/intents/${intent.intent_id}/cancel`, { method: "POST" }), onSuccess: onReset });
  const confirmed = intent.status === "confirmed";
  return (
    <>
      <Card title={confirmed ? "Goal confirmed: this is the task that will be trained, exactly as shown" : "Here is what I understood"}>
        {(confirm.isError || update.isError) && <div className="mb-3"><Notice>{explain(confirm.error ?? update.error)}</Notice></div>}
        {c.summary && <p className="mb-3 text-sm italic">{c.summary} <span className="not-italic text-muted">(the AI&apos;s words)</span></p>}
        <dl className="grid gap-x-6 gap-y-2 text-sm sm:grid-cols-[auto_1fr]">
          {c.rows.map((r) => <div key={r.label} className="contents"><dt className="font-medium">{r.label}</dt><dd className="text-muted">{r.value}</dd></div>)}
        </dl>
        {c.assumptions.length > 0 && <div className="mt-4 text-sm"><div className="font-medium">Assumptions the AI made (tell us if any is wrong)</div><ul className="list-disc pl-6 text-muted">{c.assumptions.map((a, i) => <li key={i}>{a}</li>)}</ul></div>}
        {c.data_notes.length > 0 && <div className="mt-4 text-sm"><div className="font-medium">What your data cannot fully support</div><ul className="list-disc pl-6 text-muted">{c.data_notes.map((n, i) => <li key={i}><b>{n.title}:</b> {n.message}</li>)}</ul></div>}
        <p className="mt-4 text-xs text-muted">Read by {intent.provider} / {intent.model}. {c.shared_with_ai}{intent.fallback_used && " A backup provider was used because the main one was unavailable."}</p>
        {!confirmed && (
          <div className="mt-5 space-y-4">
            <div className="flex gap-3"><Button onClick={() => confirm.mutate()} busy={confirm.isPending}>Yes, this is right</Button><Button variant="ghost" onClick={() => cancel.mutate()}>Start over</Button></div>
            <details><summary className="cursor-pointer text-sm text-muted">Not quite? Say what to change</summary>
              <form className="mt-3 flex gap-2" onSubmit={(e) => { e.preventDefault(); if (change.trim()) update.mutate(); }}>
                <Input aria-label="What should be different?" maxLength={500} placeholder="What should be different?" value={change} onChange={(e) => setChange(e.target.value)} /><Button type="submit" variant="ghost" busy={update.isPending}>Update</Button>
              </form>
            </details>
          </div>
        )}
      </Card>
      {confirmed && <TrainIt intentId={intent.intent_id} />}
    </>
  );
}

function TrainIt({ intentId }: { intentId: string }) {
  const [started, setStarted] = useState<{ job_id: number; model_name: string } | null>(null);
  const start = useMutation({ mutationFn: () => api<{ job_id: number; model_name: string }>("/models/train", { json: { intent_id: intentId } }), onSuccess: setStarted });
  const job = useQuery({
    queryKey: ["job", started?.job_id],
    queryFn: () => api<Job>(`/jobs/${started!.job_id}`),
    enabled: !!started,
    refetchInterval: (q) => (q.state.data && ["done", "failed", "cancelled"].includes(q.state.data.status) ? false : 1500),
  });
  const j = job.data;
  return (
    <Card title="Train">
      {!started ? (
        <div className="space-y-3">
          {start.isError && <Notice>{explain(start.error)}</Notice>}
          <Button onClick={() => start.mutate()} busy={start.isPending}>Train a model for this goal</Button>
        </div>
      ) : (
        <div className="space-y-3">
          <div className="flex items-center gap-2"><Badge tone={j?.status === "done" ? "ok" : j?.status === "failed" ? "bad" : "warn"}>{j?.status ?? "queued"}</Badge><span className="text-sm text-muted">{j?.message}</span></div>
          <div className="h-2 overflow-hidden rounded-full bg-line" role="progressbar" aria-valuenow={j?.progress ?? 0} aria-valuemin={0} aria-valuemax={100}><div className="h-full bg-brand transition-all" style={{ width: `${j?.progress ?? 0}%` }} /></div>
          {j?.error && <Notice>{j.error}</Notice>}
          {j?.status === "done" && <Link className="text-sm text-brand" href={`/app/models/${encodeURIComponent(started.model_name)}`}>See how it did →</Link>}
        </div>
      )}
    </Card>
  );
}

function Failed({ intent, onRetry }: { intent: Intent; onRetry: () => void }) {
  const retry = useMutation({ mutationFn: () => api(`/intents/${intent.intent_id}/retry`, { method: "POST" }), onSuccess: onRetry });
  const code = intent.error?.code;
  return (
    <Card title="It did not work">
      <p className="text-sm">{(code && AI_ERROR_HELP[code]) || intent.error?.message || "It did not work."}</p>
      {retry.isError && <div className="mt-3"><Notice>{explain(retry.error)}</Notice></div>}
      <div className="mt-3"><Button onClick={() => retry.mutate()} busy={retry.isPending}>Try again</Button></div>
    </Card>
  );
}
