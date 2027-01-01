// Inside of the container, started by browser.sh.
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { chromium } from 'playwright';

const server = createServer((request, response) => {
  const name = /^\/cases\/(\d+\.(case|answer))$/.exec(request.url)?.[1];
  if (request.method === 'PUT' && name) {
    const parts = [];
    request.on('data', (part) => parts.push(part)).on('end', () => (writeFileSync(`/cases/${name}`, Buffer.concat(parts)), response.end()));
  } else if (name) response.end(readFileSync(`/cases/${name}`));
  else if (request.url === '/page.js') response.setHeader('content-type', 'text/javascript').end(readFileSync('/app/build/browser-page.js'));
  else response.setHeader('content-type', 'text/html').end('<!doctype html><script type="module" src="/page.js"></script>');
}).listen(0);
const browser = await chromium.launch({
  args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan'],
});
const page = await browser.newPage();
page.on('console', (m) => /error|warn/.test(m.type()) && console.log(m.text().slice(0, 600)));
page.on('pageerror', (e) => console.log(e.message));
await page.goto(`http://localhost:${server.address().port}/`);
await page.waitForFunction(() => 'answer' in globalThis);
for (const name of readdirSync('/cases').filter((n) => n.endsWith('.case')).sort()) {
  const start = Date.now();
  await page.evaluate((n) => answer(n), name);
  if (Date.now() - start > 5000) console.log(name, `${((Date.now() - start) / 1000).toFixed(1)} s`);
}
await browser.close();
server.close();
