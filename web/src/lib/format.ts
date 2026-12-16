// Small pure helpers shared by the pages. React escapes text, so nothing here builds HTML;
// strings from the API or from user data are always rendered as plain text.

export const num = (v: unknown): string => {
  if (typeof v !== "number" || !Number.isFinite(v)) return "n/a";
  if (Number.isInteger(v)) return v.toLocaleString("en-US");
  const a = Math.abs(v);
  return a >= 1000 ? v.toLocaleString("en-US", { maximumFractionDigits: 0 }) : Number(v.toPrecision(4)).toString();
};

export const pct = (v: unknown): string =>
  typeof v === "number" && Number.isFinite(v) ? `${Math.round(v * 100)}%` : "n/a";

export const shortDate = (iso: string | null | undefined): string => (iso ? iso.slice(0, 16).replace("T", " ") : "");

/** Metrics where a smaller number is better; for the rest, bigger is better. */
export const LOWER_IS_BETTER = new Set(["mae", "rmse", "wape", "mape", "brier", "log_loss", "smape"]);

/** A readable message from whatever an API error carried (a string, or a list of problems). */
export function detailText(detail: unknown, fallback = "That did not work."): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const parts = detail.map((d) => (d && typeof d === "object" ? ((d as { message?: string; msg?: string }).message ?? (d as { msg?: string }).msg ?? "") : String(d))).filter(Boolean);
    if (parts.length) return parts.join("; ");
  }
  return fallback;
}

/** Plain-language help for the AI error codes the API returns. */
export const AI_ERROR_HELP: Record<string, string> = {
  llm_not_configured: "No AI provider is set up for this workspace. An admin can add one under Settings, or use the guided Train form.",
  llm_credential_invalid: "The AI provider rejected this workspace's API key. An admin needs to replace it under Settings.",
  provider_unavailable: "The AI provider seems to be down. Try again in a moment.",
  rate_limited: "The AI provider is rate limiting this workspace. Try again in a moment.",
  timeout: "The AI provider did not answer in time. Try again.",
  invalid_response: "The AI's reply could not be used. Try again, or reword your request.",
  job_failed: "The background job did not finish. Try again.",
  secrets_unavailable: "The server cannot read the stored AI key. Ask the operator.",
  provider_auth: "The provider rejected the API key. Check it, or replace it.",
  model_not_found: "The provider does not know this model for your key. Pick one from the list.",
  bad_request: "The provider refused the request. Try a different model.",
};

/** Parse a CSV into rows of objects. Handles quotes, escaped quotes and CRLF; no type guessing
 *  beyond leaving empty cells out, so the server decides what is a number. */
export function parseCsv(text: string, maxRows = 1000): { columns: string[]; rows: Record<string, string>[]; total: number } {
  const records: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let quoted = false;
  const endCell = () => { row.push(cell); cell = ""; };
  const endRow = () => { endCell(); if (!(row.length === 1 && row[0] === "")) records.push(row); row = []; };
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") endCell();
    else if (c === "\n") endRow();
    else if (c !== "\r") cell += c;
  }
  if (cell !== "" || row.length) endRow();
  const [head = [], ...body] = records;
  const columns = head.map((h) => h.trim());
  const rows = body.slice(0, maxRows).map((r) => {
    const o: Record<string, string> = {};
    columns.forEach((c, i) => { if ((r[i] ?? "").trim() !== "") o[c] = r[i].trim(); });
    return o;
  });
  return { columns, rows, total: body.length };
}

const csvCell = (v: unknown) => {
  const s = v === null || v === undefined ? "" : String(v);
  // Quote, and defuse spreadsheet formulas in downloaded files.
  const safe = /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
  return /[",\n\r]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
};
export const toCsv = (rows: Record<string, unknown>[]): string => {
  const cols = [...new Set(rows.flatMap((r) => Object.keys(r)))];
  return [cols.map(csvCell).join(","), ...rows.map((r) => cols.map((c) => csvCell(r[c])).join(","))].join("\n");
};
