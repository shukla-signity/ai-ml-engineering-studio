"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Button, Card, Empty, Field, Notice, PageHeader, Select } from "@/components/ui";
import { api, ApiError, ModelSummary } from "@/lib/api";

type Prediction = Record<string, unknown>;

export default function Predict() {
  const models = useQuery({ queryKey: ["models"], queryFn: () => api<{ models: ModelSummary[] }>("/models") });
  const live = (models.data?.models ?? []).filter((m) => m.production_version !== null);
  const [name, setName] = useState("");
  const [text, setText] = useState('[\n  { "column": "value" }\n]');
  const run = useMutation({
    mutationFn: () => {
      const rows = JSON.parse(text);
      return api<{ predictions: Prediction[]; warnings?: unknown }>(`/models/${name}/predict`, { json: { rows } });
    },
  });
  const err = run.error instanceof SyntaxError ? "That isn't valid JSON." : (run.error as ApiError | null)?.message;
  return (
    <>
      <PageHeader title="Predict" sub="Send rows to the model that is serving now." />
      {live.length === 0 && !models.isPending ? (
        <Empty title="No model is serving yet">Train a model and promote it first.</Empty>
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          <Card title="Input">
            <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
              {err && <Notice>{err}</Notice>}
              <Field label="Model">
                <Select required value={name} onChange={(e) => setName(e.target.value)}>
                  <option value="">Choose…</option>
                  {live.map((m) => <option key={m.name} value={m.name}>{m.name} (v{m.production_version})</option>)}
                </Select>
              </Field>
              <Field label="Rows (JSON)" hint="One object per row, using the same column names as the training data.">
                <textarea className="h-48 w-full rounded-lg border border-line bg-surface p-3 font-mono text-xs outline-none focus:border-brand" value={text} onChange={(e) => setText(e.target.value)} />
              </Field>
              <Button type="submit" busy={run.isPending} disabled={!name}>Predict</Button>
            </form>
          </Card>
          <Card title="Result">
            {run.data ? (
              <pre className="max-h-96 overflow-auto rounded-lg bg-bg p-3 text-xs">{JSON.stringify(run.data, null, 2)}</pre>
            ) : (
              <p className="text-sm text-muted">Predictions appear here.</p>
            )}
          </Card>
        </div>
      )}
    </>
  );
}
