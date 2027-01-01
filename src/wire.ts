// One message for everything, as in python/borrowgpu/wire.py: a line of JSON, then the numbers of the tensors.

export type DType = 'float32' | 'float16' | 'int32' | 'uint32' | 'bool';
export type Kind = { shape: number[]; dtype: DType };
export type Tensor = Kind & { data: Uint8Array<ArrayBuffer> };

export const BYTES: Record<DType, number> = { float32: 4, float16: 2, int32: 4, uint32: 4, bool: 1 };
export const count = (shape: number[]) => shape.reduce((a, b) => a * b, 1);

export function unpack<Header>(message: Uint8Array): { header: Header; tensors: Tensor[] } {
  const length = new DataView(message.buffer, message.byteOffset).getUint32(0, true);
  const { tensors: kinds, ...header } = JSON.parse(new TextDecoder().decode(message.subarray(4, 4 + length)));
  let at = 4 + length;
  const tensors = (kinds as Kind[]).map(({ shape, dtype }) => {
    if (!Object.hasOwn(BYTES, dtype)) throw new Error(`There is no type ${dtype}.`);
    const bytes = count(shape) * BYTES[dtype];
    if (!(at + bytes <= message.length)) throw new Error('The message is too short for its tensors.');
    const data = message.slice(at, at + bytes) as Uint8Array<ArrayBuffer>;
    at += Math.ceil(bytes / 4) * 4;
    return { shape, dtype, data };
  });
  return { header: header as Header, tensors };
}

export function pack(header: object, tensors: Tensor[]): Uint8Array<ArrayBuffer> {
  const described = tensors.map(({ shape, dtype }) => ({ shape, dtype }));
  let text = JSON.stringify({ ...header, tensors: described });
  text += ' '.repeat(3 - ((new TextEncoder().encode(text).length + 3) % 4));
  const line = new TextEncoder().encode(text);
  const padded = tensors.map(({ data }) => Math.ceil(data.length / 4) * 4);
  const message = new Uint8Array(4 + line.length + padded.reduce((a, b) => a + b, 0));
  new DataView(message.buffer).setUint32(0, line.length, true);
  message.set(line, 4);
  let at = 4 + line.length;
  tensors.forEach(({ data }, i) => {
    message.set(data, at);
    at += padded[i]!;
  });
  return message;
}
