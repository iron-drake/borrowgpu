// What a connected computer can ask of this page: keep tensors, run programs with them, send results back.

import { blockUntilReady, numpy as np, type Array as JaxArray } from '@jax-js/jax';
import { compile, toArray, toTensor, type Program } from './program.ts';
import type { Tensor } from './wire.ts';

export type Request =
  | { type: 'program'; id: number; program: Program }
  | { type: 'put'; ids: number[] }
  | { type: 'get'; ids: number[] }
  | { type: 'run'; program: number; inputs: number[]; outputs: number[] }
  /** The program takes the state, the number of the step and the rest. It gives the new state and the numbers to report. */
  | { type: 'loop'; program: number; state: number[]; rest: number[]; outputs: number[]; first: number; steps: number; names: string[] };

export type Progress = { step: number; steps: number; first: number; milliseconds: number; names: string[]; values: number[][] };

type Ready = { run: ReturnType<typeof compile>; constants: JaxArray[] };

const REPORT_EVERY = 250; // milliseconds
/**
 * So many steps are given to the GPU before the first of them is done. jax-js only collects work until somebody asks for
 * a result, and all tensors of a step keep their memory until then. So every step is asked for its numbers at once.
 */
const ON_THE_WAY = 2;

export class Session {
  #tensors = new Map<number, JaxArray>();
  #programs = new Map<number, Ready>();
  #stopped = false;
  readonly #onProgress: (news: Progress) => void;

  constructor(onProgress: (news: Progress) => void) {
    this.#onProgress = onProgress;
  }

  stop(): void {
    this.#stopped = true;
  }

  free(ids: number[]): void {
    for (const id of ids) {
      this.#tensors.get(id)?.dispose();
      this.#tensors.delete(id);
    }
  }

  #read(id: number): JaxArray {
    const x = this.#tensors.get(id);
    if (!x) throw new Error(`Tensor ${id} is not here any more.`);
    return x.ref;
  }

  #keep(ids: number[], arrays: JaxArray[]): void {
    ids.forEach((id, i) => this.#tensors.set(id, arrays[i]!));
  }

  async answer(request: Request, tensors: Tensor[]): Promise<{ header: object; tensors: Tensor[] }> {
    const nothing = { header: {}, tensors: [] };
    if (request.type === 'put') {
      this.#keep(request.ids, tensors.map(toArray));
      return nothing;
    }
    if (request.type === 'get') return { header: {}, tensors: await Promise.all(request.ids.map((id) => toTensor(this.#read(id)))) };
    if (request.type === 'program') {
      this.#programs.set(request.id, { run: compile(request.program), constants: tensors.map(toArray) });
      return nothing;
    }
    const program = this.#programs.get(request.program);
    if (!program) throw new Error(`Program ${request.program} is not here any more.`);
    const constants = () => program.constants.map((x) => x.ref);
    const start = performance.now();
    if (request.type === 'run') {
      const results = program.run(...request.inputs.map((id) => this.#read(id)), ...constants());
      await blockUntilReady(results);
      this.#keep(request.outputs, results);
      return { header: { milliseconds: performance.now() - start }, tensors: [] };
    }
    if (request.type !== 'loop') throw new Error('This page does not know that request.');
    return { header: await this.#loop(request, program, constants), tensors: [] };
  }

  async #loop(request: Extract<Request, { type: 'loop' }>, { run }: Ready, constants: () => JaxArray[]): Promise<object> {
    const { first, steps, names, rest } = request;
    this.#stopped = false;
    let state = request.state.map((id) => this.#read(id));
    let values: number[][] = [];
    const waiting: Promise<number[]>[] = []; // in order; the numbers of a later step can arrive first
    const start = performance.now();
    let firstStep = 0;
    let last = start;
    let done = 0;
    while (done < steps && !this.#stopped) {
      const step = np.array(Int32Array.of(first + done), { shape: [], dtype: np.int32 });
      const results = run(...state, step, ...rest.map((id) => this.#read(id)), ...constants());
      state = results.slice(0, state.length);
      waiting.push(this.#numbers(results.slice(state.length), state));
      done++;
      // Translating a program and building its shaders takes time once. Everything after the first step is the real speed.
      const report = done === 1 || done === steps || performance.now() - last > REPORT_EVERY;
      while (waiting.length >= (report ? 1 : ON_THE_WAY)) values.push((await waiting.shift())!);
      if (report) {
        last = performance.now();
        if (done === 1) firstStep = last - start;
        this.#onProgress({ step: first + done, steps: first + steps, first: first + done - values.length, milliseconds: last - start, names, values });
        values = [];
        await new Promise((resolve) => setTimeout(resolve)); // lets a stop come through
      }
    }
    while (waiting.length) values.push((await waiting.shift())!);
    if (values.length) this.#onProgress({ step: first + done, steps: first + steps, first: first + done - values.length, milliseconds: performance.now() - start, names, values });
    await blockUntilReady(state);
    this.#keep(request.outputs, state);
    return { done, firstStep, milliseconds: performance.now() - start };
  }

  /** Starts a step, and gives its numbers when it is done. */
  async #numbers(reported: JaxArray[], state: JaxArray[]): Promise<number[]> {
    if (!reported.length) await blockUntilReady(state);
    return Promise.all(reported.map(async (x) => Number((await x.data())[0])));
  }

  /** Frees everything. */
  close(): void {
    this.stop();
    this.free([...this.#tensors.keys()]);
    for (const { run, constants } of this.#programs.values()) {
      run.dispose();
      constants.forEach((x) => x.dispose());
    }
    this.#programs.clear();
  }
}
