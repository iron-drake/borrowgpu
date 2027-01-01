// Inside of a container: opens the page, writes its code to /tab/code, allows the connection, then ends it when /tab/end appears.
import { existsSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright';

const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'] });
const page = await browser.newPage({ viewport: { width: 760, height: 900 } });
const log = [];
page.on('console', (m) => log.push(m.text().slice(0, 500)));
page.on('pageerror', (e) => log.push(e.message));
await page.goto(process.argv[2]);
await page.locator('#pairing').waitFor({ timeout: 30_000 }).catch(async () => log.push(await page.locator('#state').textContent()));
writeFileSync('/tab/code', await page.locator('#code').textContent());
await page.screenshot({ path: '/tab/1-code.png' });
let code = '';
for (let i = 0; i < 600 && !(await page.locator('#asking').isVisible()); i++) {
  const now = await page.locator('#code').textContent();
  if (now !== code) writeFileSync('/tab/code', (code = now)); // it is a new one after a wrong attempt
  await page.waitForTimeout(100);
}
await page.screenshot({ path: '/tab/1-asking.png' });
await page.locator('#allow').click({ timeout: 5_000 });
for (let second = 0; second < 240 && !existsSync('/tab/end'); second += 0.25) {
  await page.waitForTimeout(250);
  if (existsSync('/tab/look') && !existsSync('/tab/2-working.png')) {
    const box = await page.locator('#chart').boundingBox();
    if (box) await page.mouse.move(box.x + box.width / 2, box.y + 60);
    await page.waitForTimeout(200);
    await page.screenshot({ path: '/tab/2-working.png', fullPage: true });
    await page.emulateMedia({ colorScheme: 'dark' });
    await page.screenshot({ path: '/tab/3-dark.png', fullPage: true });
  }
}
await page.locator('#end').click({ timeout: 5000 });
await page.waitForTimeout(500);
writeFileSync('/tab/log', JSON.stringify({ log, code: await page.locator('#code').textContent(), shown: await page.locator('#pairing').isVisible() }));
await browser.close();
