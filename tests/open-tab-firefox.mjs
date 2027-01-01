// As open-tab.mjs, in a real Firefox. Playwright's way of controlling it offers no GPU, so this speaks Marionette.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import net from 'node:net';

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const folder = (re) => `/ms-playwright/${readdirSync('/ms-playwright').find((d) => re.test(d))}`;
const gpu = `${folder(/^chromium-\d/)}/chrome-linux64/vk_swiftshader_icd.json`;
mkdirSync('/tmp/profile', { recursive: true });
const settings = { 'dom.webgpu.enabled': true, 'gfx.webgpu.ignore-blocklist': true, 'marionette.port': 2929 };
writeFileSync('/tmp/profile/user.js', Object.entries(settings).map(([k, v]) => `user_pref("${k}", ${v});`).join('\n'));
const firefox = spawn(`${folder(/^firefox/)}/firefox/firefox`, ['--headless', '--no-remote', '--profile', '/tmp/profile', '--marionette', 'about:blank'], {
  env: { ...process.env, HOME: '/tmp', VK_ICD_FILENAMES: gpu, VK_DRIVER_FILES: gpu },
  stdio: 'ignore',
});
let socket;
for (let i = 0; i < 80 && !socket; i++) {
  await sleep(300);
  socket = await new Promise((done) => {
    const s = net.connect(2929, '127.0.0.1', () => done(s)).on('error', () => done(undefined));
  });
}
let buffer = Buffer.alloc(0);
let count = 0;
const waiting = new Map();
socket.on('data', (data) => {
  buffer = Buffer.concat([buffer, data]);
  for (;;) {
    const colon = buffer.indexOf(':');
    const size = Number(buffer.subarray(0, colon));
    if (colon < 0 || buffer.length < colon + 1 + size) return;
    const message = JSON.parse(buffer.subarray(colon + 1, colon + 1 + size));
    buffer = buffer.subarray(colon + 1 + size);
    if (Array.isArray(message)) waiting.get(message[1])?.(message[2] ? { error: message[2] } : message[3]);
  }
});
const send = (name, params = {}) =>
  new Promise((done) => {
    waiting.set(++count, done);
    const text = JSON.stringify([0, count, name, params]);
    socket.write(`${Buffer.byteLength(text)}:${text}`);
  });
const js = async (script) => (await send('WebDriver:ExecuteScript', { script, args: [] })).value;
const picture = async (name) => writeFileSync(`/tab/${name}`, Buffer.from((await send('WebDriver:TakeScreenshot', { full: true })).value, 'base64'));
const until = async (script, seconds) => {
  for (let i = 0; i < seconds * 5; i++) {
    if (await js(`return ${script}`)) return;
    await sleep(200);
  }
  throw new Error(`waited for ${script}: ${await js('return document.body.innerText')}`);
};

try {
  await send('WebDriver:NewSession', { capabilities: { alwaysMatch: {} } });
  await send('WebDriver:Navigate', { url: process.argv[2] });
  await until("!document.getElementById('pairing').hidden", 40);
  await picture('1-code.png');
  writeFileSync('/tab/code', await js("return document.getElementById('code').textContent"));
  for (let i = 0, code = ''; i < 300 && (await js("return document.getElementById('asking').hidden")); i++) {
    const now = await js("return document.getElementById('code').textContent");
    if (now !== code) writeFileSync('/tab/code', (code = now));
    await sleep(200);
  }
  await js("document.getElementById('allow').click()");
  for (let i = 0; i < 800 && !existsSync('/tab/end'); i++) {
    await sleep(250);
    if (existsSync('/tab/look') && !existsSync('/tab/3-dark.png')) {
      await picture('2-working.png');
      await picture('3-dark.png');
    }
  }
  await js("document.getElementById('end').click()");
  await sleep(500);
  const shown = await js("return !document.getElementById('pairing').hidden");
  writeFileSync('/tab/log', JSON.stringify({ log: [await js('return navigator.userAgent')], code: await js("return document.getElementById('code').textContent"), shown }));
} catch (error) {
  console.log(String(error));
}
firefox.kill();
process.exit(0);
