"use client";

import { useQuery } from "@tanstack/react-query";
import { Card, Empty, PageHeader, Spinner, Table, Td } from "@/components/ui";
import { api } from "@/lib/api";

type Entry = { id: number; at: string; actor: string; action: string; tenant_id: string | null; detail: Record<string, unknown>; ip: string | null };

export default function Audit() {
  const q = useQuery({ queryKey: ["audit"], queryFn: () => api<{ entries: Entry[] }>("/platform/audit") });
  return (
    <>
      <PageHeader title="Audit log" sub="Everything the platform owner and the operator did, newest first." />
      <Card>
        {q.isPending ? <Spinner /> : q.data!.entries.length === 0 ? <Empty title="Nothing yet" /> : (
          <Table head={["When", "Who", "What", "Company", "Detail"]}>
            {q.data!.entries.map((e) => (
              <tr key={e.id}>
                <Td className="whitespace-nowrap text-muted">{new Date(e.at).toLocaleString()}</Td>
                <Td>{e.actor}</Td>
                <Td className="font-medium">{e.action}</Td>
                <Td>{e.tenant_id ?? "—"}</Td>
                <Td className="max-w-xs truncate font-mono text-xs text-muted" title={JSON.stringify(e.detail)}>{JSON.stringify(e.detail)}</Td>
              </tr>
            ))}
          </Table>
        )}
      </Card>
    </>
  );
}
