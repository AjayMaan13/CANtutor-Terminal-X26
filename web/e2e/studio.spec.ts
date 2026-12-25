import { execFileSync } from "node:child_process";
import { mkdirSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

/** Upload an 8 s clip with 3 s of silence in the middle, so "remove the pauses" has something to do. */
async function openClip(page: Page, dir: string) {
  mkdirSync(dir, { recursive: true });
  const clip = `${dir}/pauses.mp4`;
  execFileSync("ffmpeg", ["-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=8",
    "-f", "lavfi", "-i", "sine=frequency=300:duration=8", "-af", "volume=enable='between(t,2,5)':volume=0",
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", clip]);
  await page.goto("/studio");
  await page.locator('input[type="file"]').first().setInputFiles(clip);
  await expect(page.locator(".filename")).toHaveText("pauses.mp4");
  await expect(page.locator(".lengths")).toHaveText("0:08.0", { timeout: 30_000 });
  // The length shows before the audio is analysed, so wait until processing says it's done.
  await expect(page.getByRole("region", { name: "Activity" }).getByText(/Ready ·/).first()).toBeVisible({ timeout: 30_000 });
}

async function type(page: Page, sentence: string) {
  const box = page.getByLabel("What should Cut! do?");
  await box.fill(sentence);
  await box.press("Enter");
}

test("an uploaded video opens in the studio", async ({ page }, info) => {
  await openClip(page, info.outputDir);
  await expect(page.getByLabel("What should Cut! do?")).toBeVisible();
});

test("a typed request shortens the edit", async ({ page }, info) => {
  await openClip(page, info.outputDir);
  await type(page, "remove the pauses");
  await expect(page.locator(".lengths b")).toHaveText(/^0:0[4-7]\./);
});

test("undo restores the original length", async ({ page }, info) => {
  await openClip(page, info.outputDir);
  await type(page, "remove the pauses");
  await expect(page.locator(".lengths b")).toBeVisible();
  await type(page, "undo");
  await expect(page.locator(".lengths")).toHaveText("0:08.0");
});
