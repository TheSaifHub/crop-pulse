import { test as base, expect, type Page } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

/** Blocks every non-local request and fails the test if one was attempted. */
export const test = base.extend<{ external: string[] }>({
  external: [
    async ({ context }, use) => {
      const attempts: string[] = [];
      await context.route(/^(?!https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?\/)(https?|wss?):\/\//, (route) => {
        attempts.push(route.request().url());
        return route.abort("internetdisconnected");
      });
      await use(attempts);
      expect(attempts, `external requests attempted: ${attempts.join(", ")}`).toEqual([]);
    },
    { auto: true },
  ],
});
export { expect };

export async function noHorizontalOverflow(page: Page) {
  const [sw, cw] = await page.evaluate(() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]);
  expect(sw, "page must not scroll horizontally").toBeLessThanOrEqual(cw + 1);
}

const SHOTS = path.resolve(__dirname, "..", "..", "docs", "screenshots");
export async function shot(page: Page, project: string, name: string, fullPage = false) {
  fs.mkdirSync(SHOTS, { recursive: true });
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(SHOTS, `${project}-${name}.png`), fullPage, animations: "disabled" });
}

export async function setScenario(page: Page, scenario: string, plot = "gh-a") {
  const r = await page.request.post("/api/simulator/scenario", { data: { plot_id: plot, scenario } });
  expect(r.ok()).toBeTruthy();
}
