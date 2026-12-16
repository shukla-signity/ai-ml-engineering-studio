import { expect, test } from "@playwright/test";
import { admin, linkPath, PASSWORD, sampleCsv } from "./helpers";

test.describe.configure({ mode: "serial" });

test("a company owner sets a password, uploads data, trains, and predicts", async ({ page }) => {
  // The owner was created by the operator CLI; they get a set-password link.
  await page.goto(linkPath(admin("password-link", "owner@e2e.test")));
  await page.getByLabel(/^Password/).fill(PASSWORD);
  await page.getByLabel("Repeat password").fill(PASSWORD);
  await page.getByRole("button", { name: /set password|continue|save/i }).click();

  await page.waitForURL(/\/app|\/login/);
  if (page.url().includes("/login")) {
    await page.getByLabel("Email").fill("owner@e2e.test");
    await page.getByLabel(/^Password/).fill(PASSWORD);
    await page.getByRole("button", { name: "Sign in" }).click();
  }
  await expect(page.getByRole("heading", { name: /welcome/i })).toBeVisible();

  // Upload.
  await page.getByRole("link", { name: "Datasets" }).click();
  await page.locator('input[type="file"]').setInputFiles({ name: "homes.csv", mimeType: "text/csv", buffer: Buffer.from(sampleCsv()) });
  await expect(page.getByRole("cell", { name: "homes.csv" })).toBeVisible();

  // Quality report.
  await page.getByRole("link", { name: "Quality report" }).click();
  await page.getByRole("button", { name: "Analyse" }).click();
  await expect(page.getByText(/checks passed/i).first()).toBeVisible({ timeout: 60_000 });

  // Train.
  await page.getByRole("link", { name: "Train", exact: true }).click();
  await page.getByLabel("Dataset").selectOption({ index: 1 });
  await page.getByLabel("Column to predict").selectOption("price");
  await page.getByLabel("Kind of answer").selectOption("regression");
  await page.getByRole("button", { name: "Start training" }).click();
  await expect(page.getByText("done", { exact: true })).toBeVisible({ timeout: 150_000 });

  // The model page shows how it did.
  await page.getByRole("link", { name: /see how it did/i }).click();
  await expect(page.getByRole("heading", { name: "Against a trivial guess" })).toBeVisible();
  await expect(page.getByText(/trivial guess|baseline/i).first()).toBeVisible();
  await page.getByRole("tab", { name: "Versions" }).click();
  await expect(page.getByRole("cell", { name: "v1" })).toBeVisible();

  // Predict one case.
  await page.getByRole("link", { name: "Predict" }).click();
  await page.getByLabel("Model").selectOption({ index: 1 });
  await page.getByLabel(/^size/).fill("50");
  await page.getByLabel(/^kind/).fill("b");
  await page.getByRole("button", { name: "Predict", exact: true }).click();
  await expect(page.getByText(/Predicted price/i)).toBeVisible({ timeout: 30_000 });

  // The account page shows who is signed in and offers a password change.
  await page.getByRole("link", { name: "Account" }).click();
  await expect(page.getByRole("heading", { name: "Your account" })).toBeVisible();
  await expect(page.locator("dd", { hasText: "owner@e2e.test" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Change password" })).toBeVisible();
});

test("a member sees no admin controls", async ({ page, browser }) => {
  // Invite a member as the owner, then sign in as them in a clean context.
  await page.goto("/login");
  await page.getByLabel("Email").fill("owner@e2e.test");
  await page.getByLabel(/^Password/).fill(PASSWORD);
  await page.getByRole("button", { name: "Sign in" }).click();
  await page.getByRole("link", { name: "Settings" }).click();
  await page.getByLabel("Invite by email").fill("member@e2e.test");
  await page.getByRole("button", { name: "Create invite" }).click();
  const link = await page.locator(".select-all").first().innerText();

  const ctx = await browser.newContext({ baseURL: "http://localhost:3100" });
  const m = await ctx.newPage();
  await m.goto(linkPath(link));
  await m.getByLabel(/^Password/).fill(PASSWORD);
  await m.getByLabel("Repeat password").fill(PASSWORD);
  await m.getByRole("button", { name: /set password|continue|save/i }).click();
  await m.waitForURL(/\/app|\/login/);
  if (m.url().includes("/login")) {
    await m.getByLabel("Email").fill("member@e2e.test");
    await m.getByLabel(/^Password/).fill(PASSWORD);
    await m.getByRole("button", { name: "Sign in" }).click();
  }
  await m.getByRole("link", { name: "Settings" }).click();
  await expect(m.getByRole("heading", { name: "API keys" })).toBeVisible();
  await expect(m.getByText("People")).toHaveCount(0);
  await expect(m.getByText(/only an owner or admin can change/i)).toBeVisible();
  // And the server says no even if the page is bypassed.
  const res = await m.request.get("/api/users");
  expect(res.status()).toBe(403);
  await ctx.close();
});
