import { test, expect, noHorizontalOverflow, shot, setScenario } from "./fixtures";

/** The three-minute demo path, run on every viewport against the real quick model. */
test.describe.configure({ mode: "serial" });

test.beforeAll(async ({ request }) => {
  await request.post("/api/simulator/scenario", { data: { plot_id: "gh-a", scenario: "normal" } });
  await request.post("/api/simulator/reset");
});

test("overview shows simulated live data with labelled thresholds", async ({ page }, info) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Plot overview" })).toBeVisible();
  await expect(page.locator(".plot-hero").getByText("Simulated sensors")).toBeVisible();
  await expect(page.locator(".plot-hero .chip", { hasText: "Live ·" })).toBeVisible();
  await expect(page.locator(".metric")).toHaveCount(3);
  await expect(page.getByText(/illustrative software settings/)).toBeVisible();
  await noHorizontalOverflow(page);
  await shot(page, info.project.name, "overview");
});

test("scan a held-out sample, see scores and Grad-CAM, survive refresh", async ({ page }, info) => {
  await page.goto("/scan");
  await page.getByRole("listitem", { name: "Analyse sample leaf 3" }).click();
  await expect(page).toHaveURL(/\/scan\/[0-9a-f-]{36}$/);
  const result = page.getByRole("complementary", { name: "Model result" });
  await expect(result.locator(".result-label")).toHaveText(/Healthy|Early blight|Late blight|Leaf mold/);
  const label = await result.locator(".result-label").innerText();
  const score = await result.locator(".result-score").innerText();
  await page.getByRole("button", { name: /Show model attention|Attention/ }).click();
  await expect(page.getByRole("img", { name: /Grad-CAM overlay/ })).toBeVisible();
  await expect(page.getByText(/coarse/i).first()).toBeVisible();
  await noHorizontalOverflow(page);
  await shot(page, info.project.name, "scan-attention");

  await page.reload(); // SPA deep link must survive a refresh
  await expect(result.locator(".result-label")).toHaveText(label);
  await expect(result.locator(".result-score")).toHaveText(score);
});

test("same leaf, different conditions: advice changes, scores do not", async ({ page }, info) => {
  await page.goto("/history");
  await page.locator(".hist-row").first().getByTitle("Compare conditions").click();
  await expect(page).toHaveURL(/\/compare\/[0-9a-f-]{36}$/);
  const pinnedScores = await page.locator(".score-inline").innerText();
  await expect(page.locator(".snapcol.live").getByText(/no reading ≥ 85%/)).toBeVisible();

  await page.locator(".pinned-controls").getByRole("button", { name: "High humidity" }).click();
  // One reading is not enough...
  await expect(page.locator(".snapcol.live .rule-line").first()).toContainText(/1 reading|2 of 3|alert active/);
  // ...three consecutive readings raise the alert.
  await expect(page.locator(".snapcol.live .rule-line").first()).toContainText("alert active", { timeout: 20_000 });
  await expect(page.locator(".snapcol.live .rec")).toContainText(/hygrometer/);
  await expect(page.locator(".snapcol.frozen")).toContainText("Scenario: normal");
  expect(await page.locator(".score-inline").innerText()).toBe(pinnedScores);
  await noHorizontalOverflow(page);
  await shot(page, info.project.name, "compare", true);

  await page.getByRole("button", { name: "Save comparison" }).click();
  await expect(page.locator(".compare-actions .chip.ok", { hasText: "Saved" })).toBeVisible();
  const pdfHref = await page.getByRole("link", { name: "Export PDF" }).getAttribute("href");
  const pdf = await page.request.get(pdfHref!);
  expect(pdf.headers()["content-type"]).toBe("application/pdf");
  expect((await pdf.body()).subarray(0, 4).toString()).toBe("%PDF");

  await page.getByRole("button", { name: "Restore normal readings" }).click();
  await expect(page.locator(".snapcol.live .rule-line").first()).not.toContainText("alert active", { timeout: 20_000 });
  expect(await page.locator(".score-inline").innerText()).toBe(pinnedScores);
});

test("history filters and comparison list", async ({ page }, info) => {
  await page.goto("/history");
  await expect(page.locator(".hist-row").first()).toBeVisible();
  const n = await page.locator(".hist-row").count();
  await page.getByLabel("Plot", { exact: true }).selectOption("gh-b");
  await expect(page.getByText(/No scans match these filters|Greenhouse B/).first()).toBeVisible();
  await page.getByRole("button", { name: "Clear filters" }).click();
  await expect(page.locator(".hist-row")).toHaveCount(n);
  await noHorizontalOverflow(page);
  await shot(page, info.project.name, "history");
  await page.getByRole("tab", { name: "Saved comparisons" }).click();
  await expect(page.locator(".cmp-row").first()).toBeVisible();
});

test("evaluation: confusion cell opens real examples", async ({ page }, info) => {
  await page.goto("/evaluation");
  await expect(page.getByRole("heading", { name: "Confusion matrix" })).toBeVisible();
  const cells = page.getByRole("gridcell");
  await expect(cells).toHaveCount(16);
  // Click the first non-empty mistake cell if the model made any mistakes.
  const labels = await cells.evaluateAll((els) => els.map((e) => e.getAttribute("aria-label") ?? ""));
  const mistake = labels.findIndex((l) => {
    const m = l.match(/^(.*) predicted as (.*): (\d+) images$/);
    return m && m[1] !== m[2] && Number(m[3]) > 0;
  });
  if (mistake >= 0) {
    await cells.nth(mistake).click();
    await expect(page.locator(".examples img").first()).toBeVisible();
  }
  await noHorizontalOverflow(page);
  await shot(page, info.project.name, "evaluation", true);
});

test("disconnected sensors show 'environment unknown', never zeros", async ({ page }) => {
  await page.goto("/");
  await setScenario(page, "disconnected");
  await expect(page.getByText("Current environment unknown.")).toBeVisible({ timeout: 20_000 });
  await expect(page.locator(".plot-hero .chip", { hasText: "Stale ·" })).toBeVisible();
  await setScenario(page, "normal");
  await expect(page.locator(".plot-hero .chip", { hasText: "Live ·" })).toBeVisible({ timeout: 20_000 });
});
