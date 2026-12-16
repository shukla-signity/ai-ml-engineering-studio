"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useRef, useState } from "react";
import { Badge, Button, Card, Empty, Notice, PageHeader, Spinner, Table, Td } from "@/components/ui";
import { api, ApiError, Dataset } from "@/lib/api";

export default function Datasets() {
  const qc = useQueryClient();
  const file = useRef<HTMLInputElement>(null);
  const [appendTo, setAppendTo] = useState<string | null>(null);
  const list = useQuery({ queryKey: ["datasets"], queryFn: () => api<{ datasets: Dataset[] }>("/datasets") });
  const upload = useMutation({
    mutationFn: (f: File) => {
      const form = new FormData();
      form.append("file", f);
      return api(appendTo ? `/datasets/${appendTo}/append` : "/datasets", { form });
    },
    onSuccess: () => {
      setAppendTo(null);
      qc.invalidateQueries({ queryKey: ["datasets"] });
    },
  });
  const pick = (target: string | null) => {
    setAppendTo(target);
    file.current?.click();
  };
  return (
    <>
      <PageHeader
        title="Datasets"
        sub="CSV files. Adding rows to a dataset makes a new version; the old one never changes."
        action={<Button onClick={() => pick(null)} busy={upload.isPending}>Upload CSV</Button>}
      />
      <input
        ref={file}
        type="file"
        accept=".csv,text/csv"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) upload.mutate(f);
          e.target.value = "";
        }}
      />
      {upload.isError && <div className="mb-4"><Notice>{(upload.error as ApiError).message}</Notice></div>}
      <Card>
        {list.isPending ? (
          <Spinner />
        ) : list.data!.datasets.length === 0 ? (
          <Empty title="No datasets yet">Upload a CSV to begin.</Empty>
        ) : (
          <Table head={["Name", "Version", "Rows", "Columns", "Added", ""]}>
            {list.data!.datasets.map((d) => (
              <tr key={d.dataset_id}>
                <Td className="font-medium">{d.name}</Td>
                <Td>v{d.version} {!d.is_newest && <Badge>older</Badge>}</Td>
                <Td>{d.rows.toLocaleString()}</Td>
                <Td>{d.columns}</Td>
                <Td className="text-muted">{new Date(d.created_at).toLocaleString()}</Td>
                <Td className="space-x-2 text-right">
                  <Link href={`/app/datasets/${d.dataset_id}`} className="text-sm text-brand">Quality report</Link>
                  {d.is_newest && <Button variant="ghost" onClick={() => pick(d.dataset_id)}>Add rows</Button>}
                </Td>
              </tr>
            ))}
          </Table>
        )}
      </Card>
    </>
  );
}
