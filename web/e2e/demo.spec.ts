import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

test("한 글자씩 생성하고 확률 막대가 갱신된다", async ({ page }) => {
  await page.goto("./");
  await expect(page.getByRole("heading", { name: "글자를 짓는 작은 모델" })).toBeVisible();
  const chars = page.locator(".paper-text .char");
  await expect(chars.first()).toBeVisible();
  const before = await chars.count();
  await expect.poll(async () => chars.count()).toBeGreaterThan(before);
  await expect(page.locator(".bar-fill").first()).toBeVisible();
  await chars.nth(Math.min(3, before)).click();
  await expect(page.locator(".token-grid")).toContainText("확률");
});

test("모바일 너비에서 메뉴와 하단 탭이 보인다", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto("./");
  await expect(page.getByRole("button", { name: "메뉴 열기" })).toBeVisible();
  await expect(page.getByRole("tab", { name: "확률", exact: true })).toBeVisible();
  await page.screenshot({ path: "test-results/mobile.png", fullPage: false });
});

test("접근성 검사", async ({ page }) => {
  await page.goto("./");
  await expect(page.locator(".paper-text .char").first()).toBeVisible();
  const results = await new AxeBuilder({ page })
    .disableRules(["scrollable-region-focusable"])
    .analyze();
  expect(results.violations).toEqual([]);
});
