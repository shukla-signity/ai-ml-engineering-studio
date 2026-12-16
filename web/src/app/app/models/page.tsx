"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { Badge, Card, Empty, PageHeader, Spinner, Table, Td } from "@/components/ui";
import { api, ModelSummary } from "@/lib/api";

export default function Models() {
  const q = useQuery({ queryKey: ["models"], queryFn: () => api<{ models: ModelSummary[] }>("/models") });
  return (
    <>
      <PageHeader title="Models" sub="Each name keeps its versions. One version serves predictions." />
      <Card>
        {q.isPending ? (
          <Spinner />
        ) : q.data!.models.length === 0 ? (
          <Empty title="No models yet">
            <Link className="text-brand" href="/app/train">Train your first model.</Link>
          </Empty>
        ) : (
          <Table head={["Name", "Predicts", "Task", "Versions", "Serving"]}>
            {q.data!.models.map((m) => (
              <tr key={m.name}>
                <Td className="font-medium"><Link className="text-brand" href={`/app/models/${encodeURIComponent(m.name)}`}>{m.name}</Link></Td>
                <Td>{m.target}</Td>
                <Td>{m.task_type}</Td>
                <Td>{m.versions}{m.candidates > 0 && <> <Badge tone="warn">{m.candidates} new</Badge></>}</Td>
                <Td>{m.production_version ? <Badge tone="ok">v{m.production_version}</Badge> : <Badge>none</Badge>}</Td>
              </tr>
            ))}
          </Table>
        )}
      </Card>
    </>
  );
}
