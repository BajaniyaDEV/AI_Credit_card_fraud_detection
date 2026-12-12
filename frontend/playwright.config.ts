import { defineConfig } from "@playwright/test";

// Smoke test for the running dashboard. Start the API (port 8000) and the
// frontend (port 3000) first; see README "Dashboard smoke test".
export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  workers: 1,
  reporter: "list",
  use: {
    baseURL: process.env.DASHBOARD_URL ?? "http://localhost:3000",
    channel: process.env.PLAYWRIGHT_CHANNEL ?? "chrome",
    acceptDownloads: true,
  },
});
