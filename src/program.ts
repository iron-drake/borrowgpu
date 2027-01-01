// Runs a program recorded by python/borrowgpu/recorder.py with jax-js. A program can only do what is listed here: arithmetic
// on tensors. Every result is checked against the shape and type that the program announces.

import { jit, lax, numpy as np, vjp, type Array as JaxArray, type DType as JaxDType } from '@jax-js/jax';
import { count, type DType, type Kind, type Tensor } from './wire.ts';

type Literal = { value: number | boolean | string; dtype: DType };
type Value = number | Literal;
type Operation = Kind & { op: string; in: Value[]; out: number[] } & Record<string, unknown>;
export type Program = {
  version: number;
  inputs: (Kind & { id: number })[];
  constants: Kind[];
  operations: Operation[];
  outputs: Value[];
  outputTypes: Kind[];
};

type A = JaxArray;
type Number_ = A | number;

/** Functions of one tensor. */
const UNARY: Record<string, (x: A) => A> = {
  neg: (x) => x.neg(),
  exp: np.exp,
  log: np.log,
  sqrt: np.sqrt,
  sin: np.sin,
  cos: np.cos,
  tan: np.tan,
  tanh: np.tanh,
  asin: np.asin,
  atan: np.atan,
  abs: np.abs,
  // np.sign and np.rightShift of jax-js 0.1.30 are wrong for whole numbers: one fails, the other shifts in zeros.
  sign: (x) => (isWhole(x) ? np.where(x.ref.greater(0), 1, np.where(x.less(0), -1, 0)) : np.sign(x)),
  floor: np.floor,
  ceil: np.ceil,
  not: (x) => (x.dtype === 'bool' ? np.logicalNot(x) : np.invert(x)),
  is_finite: (x) => np.isfinite(x),
  erf: lax.erf,
  erfc: lax.erfc,
  expm1: np.expm1,
  log1p: np.log1p,
  logistic: (x) => np.reciprocal(np.exp(x.neg()).add(1)),
  convert: (x) => x,
};

const isWhole = (x: A) => x.dtype === 'int32' || x.dtype === 'uint32';
const asUnsigned = (x: A) => lax.bitcastConvertType(x, np.uint32);

/** Functions of two tensors. One of them can be a plain number, except where the types of both matter. */
const BINARY: Record<string, (x: Number_, y: Number_) => A> = {
  add: np.add,
  sub: np.subtract,
  mul: np.multiply,
  max: np.maximum,
  min: np.minimum,
  eq: np.equal,
  ne: np.notEqual,
  lt: np.less,
  le: np.lessEqual,
  gt: np.greater,
  ge: np.greaterEqual,
};
const BINARY_TYPED: Record<string, (x: A, y: A) => A> = {
  div: (x, y) => x.div(y),
  rem: (x, y) => x.mod(y),
  pow: np.power,
  atan2: np.atan2,
  and: (x, y) => (x.dtype === 'bool' ? np.logicalAnd(x, y) : np.bitwiseAnd(x, y)),
  or: (x, y) => (x.dtype === 'bool' ? np.logicalOr(x, y) : np.bitwiseOr(x, y)),
  xor: (x, y) => (x.dtype === 'bool' ? np.logicalXor(x, y) : np.bitwiseXor(x, y)),
  shift_left: np.leftShift,
  shift_right_arithmetic: (x, y) => {
    if (x.dtype !== 'int32') return np.rightShift(x, y);
    const flip = np.where(x.ref.less(0), -1, 0).astype(np.int32); // the bits of a negative number, turned around and back
    return np.bitwiseXor(np.rightShift(np.bitwiseXor(x, flip.ref), y), flip);
  },
  shift_right_logical: (x, y) => lax.bitcastConvertType(np.rightShift(asUnsigned(x), asUnsigned(y)), x.dtype),
};
const REDUCTIONS: Record<string, (x: A, axes: number[]) => A> = {
  reduce_sum: np.sum,
  reduce_max: np.max,
  reduce_min: np.min,
  reduce_prod: np.prod,
  reduce_and: np.all,
  reduce_or: np.any,
};

/** The other operations, with their settings. */
const OTHERS: Record<string, (x: A[], o: Operation) => A> = {
  broadcast: ([x], o) => {
    const axes = o.axes as number[];
    const wide = o.shape.map((_, axis) => (axes.includes(axis) ? x!.shape[axes.indexOf(axis)]! : 1));
    return np.broadcastTo(x!.reshape(wide), o.shape);
  },
  reshape: ([x], o) => x!.reshape(o.shape),
  transpose: ([x], o) => np.transpose(x!, o.order as number[]),
  concatenate: (x, o) => np.concatenate(x, o.axis as number),
  slice: ([x], o) => x!.slice(...(o.start as number[]).map((from, axis) => [from, (o.end as number[])[axis]!] as [number, number])),
  flip: ([x], o) => np.flip(x!, o.axes as number[]),
  pad: ([x, filler], o) => {
    const width = o.width as [number, number][];
    const inside = np.pad(np.ones(x!.shape, { dtype: np.bool }), width);
    return np.where(inside, np.pad(x!, width), filler!);
  },
  iota: (_, o) => {
    const axis = o.axis as number;
    const line = np.arange(0, o.shape[axis]!, 1, { dtype: np.int32 });
    return np.broadcastTo(line.reshape(o.shape.map((n, i) => (i === axis ? n : 1))), o.shape);
  },
  // jax-js stores every sum, also one over a single number. See emit() in recorder.py.
  store: ([x], o) => (o.dtype === 'bool' ? np.any : np.sum)(x!.reshape([...o.shape, 1]), -1),
  where: ([which, yes, no]) => np.where(which!, yes!, no!),
  bitcast: ([x], o) => lax.bitcastConvertType(x!, o.dtype as JaxDType),
  argmax: ([x], o) => np.argmax(x!, o.axis as number),
  argmin: ([x], o) => np.argmin(x!, o.axis as number),
  sort: ([x], o) => np.sort(x!, o.axis as number),
  argsort: ([x], o) => np.argsort(x!, o.axis as number),
  dot: ([x, y], o) =>
    lax.dot(x!, y!, {
      lhsContractingDims: o.left as number[],
      rhsContractingDims: o.right as number[],
      lhsBatchDims: o.leftBatch as number[],
      rhsBatchDims: o.rightBatch as number[],
    }),
  conv: ([x, kernel], o) =>
    lax.convGeneralDilated(x!, kernel!, o.strides as number[], o.padding as [number, number][], {
      lhsDilation: o.spread as number[],
      rhsDilation: o.kernelSpread as number[],
      featureGroupCount: o.groups as number,
    }),
  take: ([x, at], o) => x!.slice(...x!.shape.map((_, axis) => (axis === o.axis ? at! : ([] as [])))),
  // jax-js only offers this as the gradient of reading from the same places.
  scatter_add: ([x, at], o) => {
    // 16 bits are added up with 32: that is more exact, and Firefox cannot run the 16 bit version, see shaders.ts.
    const dtype = (o.dtype === 'float16' ? 'float32' : o.dtype) as JaxDType;
    const [read, back] = vjp((target: A) => target.slice(at!), [np.zeros(o.shape, { dtype })]);
    read.dispose();
    const [written] = back(x!.astype(dtype));
    back.dispose();
    return written as A;
  },
};

const number = ({ value }: Literal) => (typeof value === 'string' ? Number({ inf: 'Infinity', '-inf': '-Infinity' }[value] ?? 'NaN') : value);
const scalar = (x: Literal) => np.full([], number(x), { dtype: x.dtype as JaxDType });

/** A literal as a plain number leaves fewer things to compute, but it takes the type of its neighbor. */
const isPlain = (x: Value, neighbor: A) =>
  typeof x === 'object' && typeof x.value !== 'boolean' && neighbor.dtype === x.dtype && Math.abs(Number(x.value)) < 2 ** 24;

/** Does everything once with these tensors, whether they are real or only being traced. Uses up the tensors. */
function interpret(program: Program, tensors: A[]): A[] {
  const values = new Map<number, A>();
  const uses = new Map<number, number>();
  const everyUse = [...program.operations.flatMap((o) => o.in), ...program.outputs];
  for (const x of everyUse) if (typeof x === 'number') uses.set(x, (uses.get(x) ?? 0) + 1);

  const keep = (id: number, x: A) => {
    if (uses.has(id)) values.set(id, x);
    else x.dispose();
  };
  const use = (x: Value): A => {
    if (typeof x === 'object') return scalar(x);
    const value = values.get(x);
    if (!value) throw new Error(`The program uses value ${x} before it exists.`);
    const left = uses.get(x)! - 1;
    uses.set(x, left);
    if (left > 0) return value.ref;
    values.delete(x);
    return value;
  };

  const constants = tensors.slice(program.inputs.length);
  program.inputs.forEach(({ id }, i) => keep(id, tensors[i]!));

  for (const o of program.operations) {
    let result: A;
    if (o.op === 'constant') {
      result = constants[o.number as number]!;
    } else {
      result = calculate(o, use);
      if (result.dtype !== o.dtype) result = result.astype(o.dtype as JaxDType);
      if (String(result.shape) !== String(o.shape)) throw new Error(`${o.op} gives [${result.shape}] instead of [${o.shape}].`);
    }
    keep(o.out[0]!, result);
  }
  return program.outputs.map((x) => use(x));
}

function calculate(o: Operation, use: (x: Value) => A): A {
  const own = <T>(list: Record<string, T>) => (Object.hasOwn(list, o.op) ? list[o.op] : undefined);
  const unary = own(UNARY);
  if (unary) return unary(use(o.in[0]!));
  const reduce = own(REDUCTIONS);
  if (reduce) return reduce(use(o.in[0]!), o.axes as number[]);
  const typed = own(BINARY_TYPED);
  if (typed) return typed(use(o.in[0]!), use(o.in[1]!));
  const binary = own(BINARY);
  if (binary) {
    const [a, b] = o.in as [Value, Value];
    if (typeof a === 'number' && typeof b === 'object') {
      const x = use(a);
      return binary(x, isPlain(b, x) ? (number(b) as number) : scalar(b));
    }
    if (typeof b === 'number' && typeof a === 'object') {
      const y = use(b);
      return binary(isPlain(a, y) ? (number(a) as number) : scalar(a), y);
    }
    return binary(use(a), use(b));
  }
  const other = own(OTHERS);
  if (!other) throw new Error(`This page does not know the operation ${JSON.stringify(o.op)}.`);
  return other(o.in.map(use), o);
}

/** Makes one function of a program. It takes the inputs and then the constants, and uses them up. */
export function compile(program: Program): ((...tensors: A[]) => A[]) & { dispose(): void } {
  if (program.version !== 1) throw new Error(`This page cannot read programs of version ${program.version}.`);
  return jit((...tensors: A[]) => interpret(program, tensors)) as never;
}

export function toArray({ shape, dtype, data }: Tensor): A {
  const View = { float32: Float32Array, float16: Float16Array, int32: Int32Array, uint32: Uint32Array, bool: Int32Array }[dtype];
  const numbers = dtype === 'bool' ? Int32Array.from(data) : new View(data.buffer, data.byteOffset, count(shape));
  const x = np.array(numbers as Float32Array<ArrayBuffer>, { shape, dtype: (dtype === 'bool' ? 'int32' : dtype) as JaxDType });
  return dtype === 'bool' ? x.astype(np.bool) : x;
}

/** Waits for the numbers and uses up the array. */
export async function toTensor(x: A): Promise<Tensor> {
  const { shape, dtype } = x;
  const numbers = await x.data();
  const data = dtype === 'bool' ? Uint8Array.from(numbers as Int32Array) : new Uint8Array(numbers.buffer, numbers.byteOffset, numbers.byteLength).slice();
  return { shape, dtype: dtype as DType, data: data as Uint8Array<ArrayBuffer> };
}
