import { execFileSync } from "node:child_process";
import { createHmac } from "node:crypto";
import path from "node:path";

const ROOT = path.resolve(__dirname, "../..");
const PY = path.join(ROOT, ".venv/bin/python");
export const PASSWORD = "correct horse battery staple";

/** Run the operator CLI against the e2e database (the same one the stack uses). */
export function admin(...args: string[]): string {
  const base = process.env.STUDIO_DATABASE_URL ?? execFileSync("bash", ["-c", `grep -E '^STUDIO_DATABASE_URL=' .env | cut -d= -f2-`], { cwd: ROOT }).toString().trim();
  return execFileSync(PY, ["-m", "studio.admin", ...args], {
    cwd: ROOT,
    env: { ...process.env, STUDIO_DATABASE_URL: base.replace(/\/[^/]+$/, "/studio_e2e") },
  }).toString();
}

/** The path part of the first http(s) link in some CLI output (the host in it is not ours). */
export function linkPath(output: string): string {
  const m = output.match(/https?:\/\/[^\s/]+(\/[^\s]+)/);
  if (!m) throw new Error(`no link in: ${output}`);
  return m[1];
}

const B32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
/** A 6-digit TOTP code (RFC 6238, SHA-1, 30 s) for a base32 secret. */
export function totp(secret: string, at = Date.now()): string {
  let bits = "";
  for (const ch of secret.replace(/[=\s]/g, "").toUpperCase()) bits += B32.indexOf(ch).toString(2).padStart(5, "0");
  const key = Buffer.from(bits.match(/.{8}/g)!.map((b) => parseInt(b, 2)));
  const counter = Buffer.alloc(8);
  counter.writeBigUInt64BE(BigInt(Math.floor(at / 30_000)));
  const h = createHmac("sha1", key).update(counter).digest();
  const o = h[h.length - 1] & 15;
  const n = ((h[o] & 0x7f) << 24) | (h[o + 1] << 16) | (h[o + 2] << 8) | h[o + 3];
  return String(n % 1_000_000).padStart(6, "0");
}

/** A small regression CSV: price depends on size and a category. */
export function sampleCsv(rows = 240): string {
  const lines = ["size,kind,price"];
  for (let i = 0; i < rows; i++) {
    const size = 20 + ((i * 37) % 80);
    const kind = ["a", "b", "c"][i % 3];
    const price = 3 * size + { a: 10, b: 40, c: 90 }[kind as "a"] + ((i * 7919) % 11) - 5;
    lines.push(`${size},${kind},${price}`);
  }
  return lines.join("\n") + "\n";
}
