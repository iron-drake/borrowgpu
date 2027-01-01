// node tests/run-node.ts <folder> [part of parts]: answers every *.case file in the folder with an *.answer file.
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { defaultDevice, init } from '@jax-js/jax';
import { runCase } from '../src/case.ts';

const [folder, part = '0', parts = '1'] = process.argv.slice(2);
await init('wasm', 'cpu');
defaultDevice('wasm');
for (const name of readdirSync(folder!).filter((n) => n.endsWith('.case')).sort().filter((_, i) => i % Number(parts) === Number(part))) {
  const question = readFileSync(`${folder}/${name}`);
  // WebAssembly has no 16 bit numbers. The plain version in JavaScript is slow, but has them.
  defaultDevice(question.includes('"float16"') ? 'cpu' : 'wasm');
  writeFileSync(`${folder}/${name.replace('.case', '.answer')}`, await runCase(question));
}
