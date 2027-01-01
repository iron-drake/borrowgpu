// node site.ts <address of a relay> [folder]: the page for a web server that only hands out files, such as GitHub Pages.
// The relay has to allow it: borrowgpu relay --page https://name.github.io

import { cpSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';

const [relay, folder = 'site'] = process.argv.slice(2);
if (!relay || !/^https?:\/\/[^"'<>\s]+\/$/.test(relay)) throw new Error('The address of a relay is needed, with a / at its end.');
const sockets = new URL(relay).origin.replace('http', 'ws');
const policy = `default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; style-src 'unsafe-inline'; connect-src ${sockets}; base-uri 'none'`;
mkdirSync(`${folder}/assets`, { recursive: true });
for (const name of ['page.js', 'worker.js']) cpSync(`python/borrowgpu/web/${name}`, `${folder}/assets/${name}`);
const html = readFileSync('web/index.html', 'utf8')
  .replace('<html lang="en">', `<html lang="en" data-relay="${relay}">`)
  .replace('<meta charset="utf-8">', `<meta charset="utf-8">\n<meta http-equiv="Content-Security-Policy" content="${policy}">`);
if (!html.includes(relay) || !html.includes(policy)) throw new Error('index.html looks different than expected.');
writeFileSync(`${folder}/index.html`, html);
