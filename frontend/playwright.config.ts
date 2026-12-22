import { defineConfig } from "@playwright/test";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

/**
 * End-to-end tests against the real local server and the trained quick model.
 * A fresh scratch data folder is used per run, so the user's own scans are never touched.
 * External network is blocked in every test (see tests/fixtures.ts).
 */
const PORT = Number(process.env.CROPPULSE_E2E_PORT ?? 8123);
const root = path.resolve(__dirname, "..");
const py = process.platform === "win32" ? path.join(root, ".venv", "Scripts", "python.exe") : path.join(root, ".venv", "bin", "python");
const dataDir = path.join(os.tmpdir(), `croppulse-e2e-${process.pid}`);

export default defineConfig({
  testDir: "./tests",
  outputDir: path.join(os.tmpdir(), "croppulse-e2e-results"),
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    trace: "retain-on-failure",
    timezoneId: "Asia/Kolkata",
    locale: "en-IN",
  },
  projects: [
    { name: "desktop-1366", use: { viewport: { width: 1366, height: 768 } } },
    { name: "desktop-1440", use: { viewport: { width: 1440, height: 900 } } },
    { name: "mobile-390", use: { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true, deviceScaleFactor: 2 } },
  ],
  webServer: {
    command: `"${py}" -m croppulse_api.server --port ${PORT}`,
    url: `http://127.0.0.1:${PORT}/api/health`,
    reuseExistingServer: false,
    timeout: 90_000,
    env: {
      CROPPULSE_ROOT: root,
      CROPPULSE_DATA_DIR: dataDir,
      CROPPULSE_PROFILE: "quick",
      CROPPULSE_SIM_INTERVAL: "1",
      CROPPULSE_STALE_SECONDS: "6",
      TORCH_HOME: path.join(root, "data", "torch-cache"),
    },
  },
});
