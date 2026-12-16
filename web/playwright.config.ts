import { defineConfig } from "@playwright/test";

// Run with `npm run e2e` (needs the dev Postgres from `docker compose up -d --wait`, the
// Python venv, and `npx playwright install chromium`). e2e/stack.sh builds a throwaway stack.
export default defineConfig({
  testDir: "./e2e",
  timeout: 180_000,
  workers: 1,
  fullyParallel: false,
  reporter: [["list"]],
  use: { baseURL: "http://localhost:3100", trace: "retain-on-failure" },
  webServer: { command: "bash e2e/stack.sh", url: "http://localhost:3100", timeout: 300_000, reuseExistingServer: false, stdout: "pipe", stderr: "pipe" },
});
