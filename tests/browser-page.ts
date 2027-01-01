import { defaultDevice, init } from '@jax-js/jax';
import { runCase } from '../src/case.ts';
import { withoutPointers } from '../src/shaders.ts';

withoutPointers();
const ready = init('webgpu').then(() => defaultDevice('webgpu'));
Object.assign(globalThis, {
  async answer(name: string) {
    await ready;
    const answer = await runCase(new Uint8Array(await (await fetch(`/cases/${name}`)).arrayBuffer()));
    await fetch(`/cases/${name.replace('.case', '.answer')}`, { method: 'PUT', body: answer });
  },
});
