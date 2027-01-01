// Runs one test case: a program with its inputs. Used by the tests in Node and in a browser.

import { compile, toArray, toTensor, type Program } from './program.ts';
import { pack, unpack, type Tensor } from './wire.ts';

/** `rounds`: how often the program runs, with its first results as the first inputs of the next round. */
type Case = { program: Program; rounds: number };

export async function runCase(message: Uint8Array): Promise<Uint8Array<ArrayBuffer>> {
  try {
    const { header, tensors } = unpack<Case>(message);
    const { program, rounds } = header;
    const run = compile(program);
    const arrays = tensors.map(toArray);
    const inputs = arrays.slice(0, program.inputs.length);
    const constants = arrays.slice(program.inputs.length);
    const extra = program.outputs.length - 1; // the last result of a training step is its loss
    const collected: Tensor[] = [];
    const milliseconds: number[] = [];
    let results: typeof arrays = [];
    for (let round = 0; round < rounds; round++) {
      const start = performance.now();
      results = run(...inputs.map((x) => (round === rounds - 1 ? x : x.ref)), ...constants.map((x) => x.ref));
      if (rounds > 1) {
        collected.push(await toTensor(results.at(-1)!));
        if (round < rounds - 1) inputs.splice(0, extra, ...results.slice(0, extra)).forEach((x) => x.dispose());
      }
      milliseconds.push(performance.now() - start);
    }
    const last = await Promise.all((rounds > 1 ? results.slice(0, extra) : results).map(toTensor));
    constants.forEach((x) => x.dispose());
    run.dispose();
    return pack({ milliseconds, losses: collected.length }, [...collected, ...last]);
  } catch (error) {
    return pack({ error: String((error as Error).stack ?? error).slice(0, 1500) }, []);
  }
}
