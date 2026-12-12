import { expect, test } from "@playwright/test";
import path from "node:path";

const batchFile = path.resolve(__dirname, "../../data/batch/batch_1000.csv");

test("scores the fraud example at the 10.0% threshold and explains it", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Live monitoring")).toBeVisible();
  await page.getByRole("button", { name: "Transactions" }).click();
  await page.getByRole("button", { name: "+ Score transaction" }).click();
  await page.getByRole("button", { name: "Load fraud example" }).click();
  await page.getByRole("button", { name: /Run fraud check/ }).click();
  const decision = page.locator(".decision-card");
  await expect(decision.locator("> strong")).toHaveText("FRAUD");
  await expect(decision.locator(".decision-meta")).toContainText("Threshold10.0%");
  await page.getByRole("button", { name: /Why did the model decide this/ }).click();
  await expect(page.locator(".explanation-box")).toContainText("SHAP shows contribution");
  await expect(page.locator(".fraud-contributor").first()).toBeVisible();
});

test("review queue shows the daily capacity and an overflow section", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /Review queue/ }).click();
  await expect(page.locator(".capacity-meter")).toContainText(/\d+ of 250 used today/);
  await expect(page.getByRole("heading", { name: "Overflow" })).toBeVisible();
  const scores = await page.locator(".queue-panel:not(.overflow-panel) .queue-score").allTextContents();
  const values = scores.map((text) => parseFloat(text));
  expect(values).toEqual([...values].sort((a, b) => b - a));
});

test("model health shows the 10.0% operating threshold", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Model health" }).click();
  await expect(page.getByText("Classification threshold: 10.0%")).toBeVisible();
});

test("uploads a batch CSV and downloads the scored results", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Transactions" }).click();
  const download = page.waitForEvent("download");
  await page.locator(".upload-button input[type=file]").setInputFiles(batchFile);
  expect((await download).suggestedFilename()).toBe("fraudsignal-batch-results.csv");
  await expect(page.locator(".batch-status")).toContainText("1000 transactions scored. Results downloaded.");
});
