/**
 * UI verification harness.
 *
 * Boots nothing itself: point it at a running server (production build is
 * fastest) and it drives the real app in Chromium, saving screenshots so layout
 * and interaction problems can be seen instead of described.
 *
 *   NODE_ENV=production PORT=3100 npx tsx server.ts &
 *   node scripts/ui-screenshots.mjs http://127.0.0.1:3100 /downloads/ui-shots
 *
 * Requires the `playwright` dev dependency and its Chromium download
 * (`npx playwright install chromium`).
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const baseUrl = process.argv[2] || 'http://127.0.0.1:3100';
const outDir = process.argv[3] || '/downloads/ui-shots';
const password = process.env.SHOT_PASSWORD || 'shot-pass-2026';

fs.mkdirSync(outDir, { recursive: true });

const browser = await chromium.launch();
const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
const page = await context.newPage();
const problems = [];

page.on('console', (msg) => {
  if (msg.type() === 'error') problems.push(`console: ${msg.text().slice(0, 300)}`);
});
page.on('pageerror', (err) => problems.push(`pageerror: ${String(err).slice(0, 300)}`));
page.on('response', (resp) => {
  // /api/auth/me 401 is the normal "not signed in yet" answer on the login page.
  if (resp.status() >= 400 && !resp.url().includes('/api/auth/me')) {
    problems.push(`http ${resp.status()}: ${resp.url().slice(0, 200)}`);
  }
});

async function shot(name, opts = {}) {
  const file = path.join(outDir, `${name}.png`);
  await page.screenshot({ path: file, fullPage: Boolean(opts.fullPage) });
  console.log(`shot ${file}`);
}

await page.goto(baseUrl, { waitUntil: 'networkidle' });
await page.waitForTimeout(400);
await shot('01-login');

// Sign in with the default password, then clear the forced change.
await page.fill('input[type="text"]', 'mohamed');
await page.fill('input[type="password"]', '000000');
await page.click('button[type="submit"]');
await page.waitForTimeout(900);
await shot('02-forced-password-change');

const pwInputs = page.locator('input[type="password"]');
const count = await pwInputs.count();
if (count >= 3) {
  await pwInputs.nth(0).fill('000000');
  await pwInputs.nth(1).fill(password);
  await pwInputs.nth(2).fill(password);
  await page.click('button[type="submit"]');
  await page.waitForTimeout(1800);
}
await shot('03-worklist');
await shot('03-worklist-full', { fullPage: true });

// Open the first farm in the worklist.
try {
  await page.getByRole('button', { name: /ابدأ من أول مزرعة/ }).click({ timeout: 6000 });
  await page.waitForTimeout(2500);
  await shot('04-review');
  // The app scrolls inside its own panes, so fullPage captures nothing extra:
  // wheel through the review pane and shoot each screenful instead.
  await page.mouse.move(700, 500);
  for (let i = 1; i <= 4; i++) {
    await page.mouse.wheel(0, 760);
    await page.waitForTimeout(500);
    await shot(`04-review-scroll-${i}`);
  }
} catch (err) {
  problems.push(`could not open a farm: ${String(err).slice(0, 200)}`);
}

// Narrow viewport, to catch layouts that only work on a desktop.
await page.setViewportSize({ width: 390, height: 844 });
await page.waitForTimeout(600);
await shot('05-mobile');
await page.setViewportSize({ width: 1440, height: 900 });

const report = { url: baseUrl, outDir, problems };
fs.writeFileSync(path.join(outDir, 'problems.json'), JSON.stringify(report, null, 2));
console.log(JSON.stringify(report, null, 2));

await browser.close();
