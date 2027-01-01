// node build.ts [input output]: bundles the page, or one file for the tests. Three places of jax-js 0.1.30 are changed
// on the way, all about memory. If a place looks different, the build stops.

import { readFile } from 'node:fs/promises';
import { build, type Plugin } from 'esbuild';

type Change = { file: RegExp; old: string; now: string };

const CHANGES: Change[] = [
  {
    // A compiled function collected all of its operations before the first one ran. So all tensors in between needed
    // memory at the same time. On WebGPU each operation now goes to the GPU at once, and the next ones reuse its memory.
    file: /index\.js$/,
    old: 'pending.push(new PendingExecute(this.backend, step.source, inputs, outputs));',
    now: `const exe = new PendingExecute(this.backend, step.source, inputs, outputs);
				if (this.backend.type === "webgpu") {
					exe.prepareSync();
					exe.submit();
				} else pending.push(exe);`,
  },
  {
    // For that, whatever its inputs are waiting for has to go first.
    file: /index\.js$/,
    old: 'const { outputs, pending } = jitCompile(backend, jaxpr).execute(args.map((x) => x._realizeSource()));',
    now: `const sources = args.map((x) => x._realizeSource());
				if (backend.type === "webgpu") for (const exe of new Set(args.flatMap((x) => x.#pending))) {
					exe.prepareSync();
					exe.submit();
				}
				const { outputs, pending } = jitCompile(backend, jaxpr).execute(sources);`,
  },
  {
    // Memory that is not in use is kept for later. This gives it back, see src/memory.ts.
    file: /webgpu-.*\.js$/,
    old: 'this.#reusableZsb = this.#createBuffer(4);',
    now: `this.#reusableZsb = this.#createBuffer(4);
		globalThis.giveBackUnusedBuffers = () => {
			for (const bucket of this.#bufferPool.values()) for (const buffer of bucket) buffer.destroy();
			this.#bufferPool.clear();
		};`,
  },
];

const changeJaxJs: Plugin = {
  name: 'change jax-js',
  setup({ onLoad, onEnd }) {
    const made = new Set<Change>();
    onLoad({ filter: /@jax-js[\\/]jax[\\/]dist[\\/].*\.js$/ }, async ({ path }) => {
      let contents = await readFile(path, 'utf8');
      for (const change of CHANGES.filter((c) => c.file.test(path))) {
        if (contents.split(change.old).length !== 2) throw new Error(`jax-js has changed, see build.ts: ${change.old}`);
        contents = contents.replace(change.old, () => change.now);
        made.add(change);
      }
      return { contents };
    });
    onEnd(() => {
      if (made.size !== CHANGES.length) throw new Error('A file of jax-js was not found, see build.ts.');
    });
  },
};

const [input, output] = process.argv.slice(2);
const options = { bundle: true, format: 'esm', logLevel: 'warning' } as const;
if (input) await build({ ...options, entryPoints: [input], outfile: output!, plugins: [changeJaxJs] });
else {
  await build({ ...options, entryPoints: ['web/worker.ts'], outdir: 'python/borrowgpu/web', minify: true, plugins: [changeJaxJs] });
  await build({ ...options, entryPoints: ['web/page.ts'], outdir: 'python/borrowgpu/web', minify: true });
}
