import path from "node:path";
import { fileURLToPath } from "node:url";
import { test, expect, noHorizontalOverflow, shot } from "./fixtures";

/** What the presenter shows from the sample tray and from demo-images/, against the real models. */
test.describe.configure({ mode: "serial" });
const IMAGES = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "demo-images");
const DISEASE = /Healthy|Early blight|Late blight|Leaf mold/;

test("all eight tray leaves pass the checks and match their reference label", async ({ page }) => {
  test.setTimeout(120_000);
  await page.goto("/scan");
  const result = page.getByRole("complementary", { name: "Model result" });
  await expect(page.getByRole("listitem", { name: /Analyse sample leaf/ })).toHaveCount(8);
  let last = page.url();
  for (let i = 1; i <= 8; i++) {
    await page.getByRole("listitem", { name: `Analyse sample leaf ${i}` }).click();
    await expect.poll(() => page.url()).not.toBe(last);
    last = page.url();
    await expect(result.locator(".result-label")).toHaveText(DISEASE);
    await expect(result.locator(".check.pass")).toHaveCount(4);
    await result.getByRole("button", { name: "Reveal reference label" }).click();
    await expect(result.locator(".reference")).toContainText("Matches prediction");
    await page.getByRole("button", { name: "Show model attention" }).click();
    await expect(page.getByRole("img", { name: /Grad-CAM overlay/ })).toBeVisible();
  }
  await noHorizontalOverflow(page);
});

for (const [file, title, stage, name] of [
  ["1-banana-leaf.jpeg", "Unsupported crop", "Tomato", "scan-banana"],
  ["2-tomato-field-photo.jpg", "Unable to verify", "Photo style", "scan-field"],
  ["3-not-a-leaf.jpg", "Invalid image", "Plant leaf", ""],
] as const) {
  test(`demo image ${file} is stopped: ${title}`, async ({ page }, info) => {
    await page.goto("/scan");
    await page.locator('input[type="file"]').first().setInputFiles(path.join(IMAGES, file));
    const result = page.getByRole("complementary", { name: "Model result" });
    await expect(result.locator(".result-label")).toHaveText(title);
    await expect(result.locator(".check.fail")).toContainText(stage);
    await expect(result).not.toContainText(DISEASE);
    await noHorizontalOverflow(page);
    if (name) await shot(page, info.project.name, name);
  });
}

test("known limitation: the Septoria leaf passes, but is flagged for review", async ({ page }) => {
  await page.goto("/scan");
  await page.locator('input[type="file"]').first().setInputFiles(path.join(IMAGES, "4-known-limitation-septoria.jpg"));
  const result = page.getByRole("complementary", { name: "Model result" });
  await expect(result.locator(".result-label")).toHaveText(DISEASE);
  await expect(result).toContainText("Needs review");
});
