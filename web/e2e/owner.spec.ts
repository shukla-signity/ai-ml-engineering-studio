import { expect, test } from "@playwright/test";
import { admin, linkPath, PASSWORD, totp } from "./helpers";

test("the platform owner creates a company and the invite works", async ({ page, browser }) => {
  await page.goto(linkPath(admin("create-platform-admin", "boss@platform.test")));
  await page.getByLabel(/^Password/).fill(PASSWORD);
  await page.getByRole("button", { name: "Continue" }).click();
  const secret = (await page.locator(".select-all").innerText()).trim();
  await page.getByLabel("Code from the app").fill(totp(secret));
  await page.getByRole("button", { name: "Confirm" }).click();
  await expect(page.getByText("Save your recovery codes")).toBeVisible();
  await page.getByRole("button", { name: "I have saved them" }).click();

  await page.getByRole("button", { name: "New company" }).click();
  await page.getByLabel("Short id").fill("globex");
  await page.getByLabel("Name").fill("Globex");
  await page.getByLabel("Owner's email").fill("ceo@globex.test");
  await page.getByRole("button", { name: /create and get invite link/i }).click();
  const link = await page.locator(".select-all").first().innerText();
  await expect(page.getByRole("link", { name: "Globex" })).toBeVisible();

  // The invited owner sets a password and signs in; the console showed counts only.
  const ctx = await browser.newContext({ baseURL: "http://localhost:3100" });
  const c = await ctx.newPage();
  await c.goto(linkPath(link));
  await c.getByLabel(/^Password/).fill(PASSWORD);
  await c.getByLabel("Repeat password").fill(PASSWORD);
  await c.getByRole("button", { name: /set password|continue|save/i }).click();
  await c.waitForURL(/\/app|\/login/);
  if (c.url().includes("/login")) {
    await c.getByLabel("Email").fill("ceo@globex.test");
    await c.getByLabel(/^Password/).fill(PASSWORD);
    await c.getByRole("button", { name: "Sign in" }).click();
  }
  await expect(c.getByRole("heading", { name: /welcome/i })).toBeVisible();
  // A company session cannot reach the owner console API.
  expect((await c.request.get("/api/platform/companies")).status()).toBeGreaterThanOrEqual(401);
  await ctx.close();
});
