"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";
import { Badge, Button, Card, Field, Notice, PageHeader, Select } from "@/components/ui";
import { api, ApiError, Dataset, Job } from "@/lib/api";

type DatasetDetail = { columns: { name: string }[] };

export default function Train() {
  const list = useQuery({ queryKey: ["datasets"], queryFn: () => api<{ datasets: Dataset[] }>("/datasets") });
  const [dataset, setDataset] = useState("");
  const [target, setTarget] = useState("");
  const [task, setTask] = useState("regression");
  const [jobId, setJobId] = useState<number | null>(null);
  const [modelName, setModelName] = useState("");
  const detail = useQuery({
    queryKey: ["dataset", dataset],
    queryFn: () => api<DatasetDetail>(`/datasets/${dataset}`),
    enabled: !!dataset,
  });
  const job = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => api<Job>(`/jobs/${jobId}`),
    enabled: jobId !== null,
    refetchInterval: (q) => (q.state.data && ["done", "failed", "cancelled"].includes(q.state.data.status) ? false : 1500),
  });
  const start = useMutation({
    mutationFn: () => api<{ job_id: number; model_name: string }>("/models/train", { json: { dataset_id: dataset, target, task } }),
    onSuccess: (r) => { setJobId(r.job_id); setModelName(r.model_name); },
  });
  const newest = (list.data?.datasets ?? []).filter((d) => d.is_newest);
  return (
    <>
      <PageHeader title="Train a model" sub="Pick the data and what you want to predict. The studio tries several approaches and keeps the best." />
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="What to predict">
          <form
            className="space-y-4"
            onSubmit={(e) => {
              e.preventDefault();
              setJobId(null);
              start.mutate();
            }}
          >
            {start.isError && <Notice>{(start.error as ApiError).message}</Notice>}
            <Field label="Dataset">
              <Select required value={dataset} onChange={(e) => { setDataset(e.target.value); setTarget(""); }}>
                <option value="">Choose…</option>
                {newest.map((d) => <option key={d.dataset_id} value={d.dataset_id}>{d.name} (v{d.version}, {d.rows} rows)</option>)}
              </Select>
            </Field>
            <Field label="Column to predict">
              <Select required value={target} onChange={(e) => setTarget(e.target.value)} disabled={!detail.data}>
                <option value="">Choose…</option>
                {detail.data?.columns.map((c) => <option key={c.name}>{c.name}</option>)}
              </Select>
            </Field>
            <Field label="Kind of answer" hint="A number (price, demand) or a category (yes/no, plan type).">
              <Select value={task} onChange={(e) => setTask(e.target.value)}>
                <option value="regression">A number</option>
                <option value="classification">A category</option>
              </Select>
            </Field>
            <Button type="submit" busy={start.isPending} disabled={!dataset || !target}>Start training</Button>
          </form>
        </Card>
        <Card title="Progress">
          {!job.data ? (
            <p className="text-sm text-muted">Training runs in the background. You can leave this page.</p>
          ) : (
            <div className="space-y-3">
              <div className="flex items-center gap-2">
                <Badge tone={job.data.status === "done" ? "ok" : job.data.status === "failed" ? "bad" : "warn"}>{job.data.status}</Badge>
                <span className="text-sm text-muted">{job.data.message}</span>
              </div>
              <div className="h-2 overflow-hidden rounded-full bg-line" role="progressbar" aria-valuenow={job.data.progress} aria-valuemin={0} aria-valuemax={100}>
                <div className="h-full bg-brand transition-all" style={{ width: `${job.data.progress}%` }} />
              </div>
              {job.data.error && <Notice>{job.data.error}</Notice>}
              {job.data.status === "done" && <Link href={`/app/models/${encodeURIComponent(modelName)}`} className="text-sm text-brand">See how it did →</Link>}
            </div>
          )}
        </Card>
      </div>
    </>
  );
}
