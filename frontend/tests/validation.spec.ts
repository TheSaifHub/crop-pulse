import path from "node:path";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import type { APIRequestContext, Page } from "@playwright/test";
import { test, expect, noHorizontalOverflow, shot } from "./fixtures";

/** Input validation and plot consistency, against the real server, disease model and validator. */
test.describe.configure({ mode: "serial" });
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const TRAY = path.resolve(__dirname, "..", "..", "artifacts", "quick", "demo_tray");
const DISEASE = /Healthy|Early blight|Late blight|Leaf mold/;
let rejectedId = "";

/** An unrelated picture drawn in the browser: coloured shapes, no leaf. */
async function drawing(page: Page): Promise<Buffer> {
  const url = await page.evaluate(() => {
    const c = document.createElement("canvas");
    c.width = 640; c.height = 480;
    const g = c.getContext("2d")!;
    g.fillStyle = "#dfe8f5"; g.fillRect(0, 0, 640, 480);
    for (let i = 0; i < 60; i++) {
      g.fillStyle = `hsl(${(i * 47) % 360} 70% ${35 + (i % 5) * 8}%)`;
      g.fillRect((i * 97) % 600, (i * 61) % 440, 30 + (i % 7) * 12, 20 + (i % 5) * 14);
    }
    g.fillStyle = "#111"; g.font = "bold 64px sans-serif"; g.fillText("RECEIPT 2041", 60, 250);
    return c.toDataURL("image/png");
  });
  return Buffer.from(url.split(",")[1], "base64");
}

async function supportedScan(request: APIRequestContext, plot: string): Promise<string> {
  const { samples } = await (await request.get("/api/samples")).json();
  for (const s of samples) {
    const r = await (await request.post("/api/scans/sample", { data: { sample_id: s.sample_id, plot_id: plot } })).json();
    if (r.kind === "scan") return r.id;
  }
  throw new Error("no sample leaf passed input validation");
}

test("uploading an unrelated picture gives no disease output", async ({ page }, info) => {
  await page.goto("/scan");
  const file = { name: "Tomato___Early_blight.png", mimeType: "image/png", buffer: await drawing(page) };
  await page.locator('input[type="file"]').first().setInputFiles(file);
  await expect(page).toHaveURL(/\/scan\/[0-9a-f-]{36}$/);
  rejectedId = page.url().split("/").pop()!;
  const result = page.getByRole("complementary", { name: "Model result" });
  await expect(result.locator(".result-label")).toHaveText(/Invalid image|Unsupported crop|Unable to verify/);
  await expect(result).toContainText("CropPulse currently supports tomato leaves only.");
  await expect(result).toContainText("Retake the photo");
  await expect(result).not.toContainText(DISEASE);
  await expect(page.getByRole("button", { name: /attention/i })).toHaveCount(0);
  await expect(page.getByRole("link", { name: "Compare conditions" })).toHaveCount(0);
  await noHorizontalOverflow(page);
  await shot(page, info.project.name, "scan-rejected");
});

test("camera capture uses the same check", async ({ page }) => {
  await page.goto("/scan");
  await page.locator('input[type="file"][capture]').setInputFiles({ name: "photo.png", mimeType: "image/png", buffer: await drawing(page) });
  await expect(page).toHaveURL(/\/scan\/[0-9a-f-]{36}$/);
  await expect(page.getByRole("region", { name: "Leaf photo" })).toContainText("Camera");
  await expect(page.locator(".result-card")).not.toContainText(DISEASE);
});

test("rejected photo: history, comparison and report stay free of disease results", async ({ page, request }, info) => {
  await page.goto("/history");
  await page.getByLabel("Input check").selectOption("rejected");
  const row = page.locator(".hist-row.rejected").first();
  await expect(row).toContainText("No disease result");
  await expect(page.locator(".hist-row:not(.rejected)")).toHaveCount(0);
  await expect(page.locator(".hist-list")).not.toContainText(DISEASE);
  await noHorizontalOverflow(page);
  await shot(page, info.project.name, "history-rejected");
  await page.goto(`/compare/${rejectedId}`);
  await expect(page.getByRole("heading", { name: "Comparison unavailable" })).toBeVisible();
  await expect(page.locator(".snapcol")).toHaveCount(0);
  expect((await request.post(`/api/scans/${rejectedId}/gradcam`)).status()).toBe(409);
  const pdf = await request.get(`/api/scans/${rejectedId}/report.pdf`);
  expect(pdf.headers()["content-disposition"]).toContain("croppulse-validation-");
});

test("a supported leaf uploaded as a file still gets a result", async ({ page, request }) => {
  const id = await supportedScan(request, "gh-a");
  const png = await (await request.get(`/api/scans/${id}/image`)).body();
  expect(fs.existsSync(TRAY)).toBeTruthy();
  await page.goto("/scan");
  await page.locator('input[type="file"]').first().setInputFiles({ name: "banana.png", mimeType: "image/png", buffer: png });
  await expect(page.locator(".result-card .result-label")).toHaveText(DISEASE);
  await expect(page.locator(".result-card")).toContainText("Supported tomato leaf");
});

test("header, scan, scenario panel and readings always refer to the same plot", async ({ page, request }) => {
  const a = await supportedScan(request, "gh-a");
  const b = await supportedScan(request, "gh-b");
  const header = (name: string) => page.getByRole("group", { name: "Active plot" }).getByRole("button", { name: new RegExp(name) });
  const agrees = async (name: string) => {
    await expect(header(name)).toHaveAttribute("aria-pressed", "true");
    await expect(page.locator(".scenario .upper")).toContainText(name);
  };
  // The reported bug: header on Greenhouse A while a Greenhouse B scan is open.
  await page.goto("/");
  await header("Greenhouse A").click();
  await agrees("Greenhouse A");
  await page.goto(`/compare/${b}`);
  await agrees("Greenhouse B");
  await expect(page.locator(".pinned")).toContainText("Greenhouse B");

  await header("Greenhouse A").click();
  await expect(page).toHaveURL(/\/compare$/);
  await agrees("Greenhouse A");
  await expect(page.locator(".pinned")).toContainText("Pinned scan · Greenhouse A");

  // Scenario changes go to the plot on screen, and only there.
  await page.goto(`/compare/${b}`);
  await agrees("Greenhouse B");
  await page.locator(".pinned-controls").getByRole("button", { name: "Low soil moisture" }).click();
  await expect(page.locator(".snapcol.live")).toContainText("Scenario: low soil moisture");
  const plots = (await (await request.get("/api/plots")).json()).plots as { id: string; scenario: string }[];
  expect(plots.find((p) => p.id === "gh-b")!.scenario).toBe("low_soil_moisture");
  expect(plots.find((p) => p.id === "gh-a")!.scenario).toBe("normal");
  await request.post("/api/simulator/scenario", { data: { plot_id: "gh-b", scenario: "normal" } });

  await page.goto(`/scan/${a}`);
  await expect(header("Greenhouse A")).toHaveAttribute("aria-pressed", "true");
  await page.goto("/history");
  await page.getByLabel("Plot", { exact: true }).selectOption("gh-b");
  await expect(header("Greenhouse B")).toHaveAttribute("aria-pressed", "true");
  await header("Greenhouse A").click();
  await expect(page.getByLabel("Plot", { exact: true })).toHaveValue("gh-a");
  await page.goto("/");
  await agrees("Greenhouse A");
});
