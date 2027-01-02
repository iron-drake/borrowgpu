// Talks to the relay and computes, away from the page itself. So the page stays usable, and a tab in the background is
// slowed down less.

import { defaultDevice, getWebGPUDevice, init } from '@jax-js/jax';
import { keepFirefoxLooking } from '../src/firefox-gpu.ts';
import { Collector, CONFIRMATION, toFrames } from '../src/frames.ts';
import { giveBack, limitMemory } from '../src/memory.ts';
import { accept, asBytes, type Asker, type Cipher, encode, type Hello, newSecret, openHello } from '../src/secure.ts';
import { withoutPointers } from '../src/shaders.ts';
import { Session, type Progress, type Request } from '../src/session.ts';
import { pack, unpack, type Tensor } from '../src/wire.ts';

type Bytes = Uint8Array<ArrayBuffer>;
export type News =
  | { type: 'ready'; gpu: string; limit: number }
  | { type: 'impossible'; reason: string }
  | { type: 'code'; code: string; version: string }
  | { type: 'asks'; name: string }
  | { type: 'connected'; name: string }
  | { type: 'disconnected' }
  | { type: 'offline'; reason?: string }
  | { type: 'job'; text: string; failed?: boolean }
  | { type: 'progress'; progress: Progress; used: number }
  | { type: 'offer'; sdp: string; servers: RTCIceServer[] }
  | { type: 'frame'; frame: Bytes }
  | { type: 'hang up' };
export type Order =
  | { type: 'start'; limit: number; relay: string }
  | { type: 'allow' | 'refuse' | 'end' }
  // The direct line lives in the page, because workers cannot have one in every browser.
  | { type: 'answer'; sdp?: string }
  | { type: 'frame'; frame: Bytes }
  | { type: 'sent'; bytes: number };

const tell = (news: News, transfer: Transferable[] = []) => postMessage(news, { transfer });
let socket: WebSocket | undefined;
let session: Session | undefined;
let used = () => 0;
let peak = () => 0;
let facts: object = {};
let queue = Promise.resolve();

/** Who wants to compute here and knows the secret, but is not allowed yet. */
let relay = '';
let wait = 3000; // milliseconds until the next attempt
let asking: { hello: Hello; secret: Bytes; asker: Asker; servers: RTCIceServer[] } | undefined;
let renewing: ReturnType<typeof setTimeout> | undefined;
/** The second part of the code. The relay only knows the first. */
let secret = '';
/** With these, the same computer comes back without a code, until the connection is ended here. */
let again: { key: string; secret: Bytes } | undefined;
type Path = { send(frame: Bytes): void | Promise<void> };
type Line = { cipher: Cipher; collector: Collector; sending: Promise<void>; receiving: Promise<void>; path: Path; confirms: boolean };
let line: Line | undefined;

/** Frames on their way through the relay. Python confirms each, so that none pile up there. */
const MOST_OPEN = 16;
let open = 0;
let confirmed: (() => void) | undefined;
const throughRelay: Path = {
  async send(frame) {
    if (socket?.readyState !== WebSocket.OPEN) return;
    socket.send(frame);
    if (!line?.confirms || frame.length === 1) return;
    open++;
    while (open >= MOST_OPEN) await new Promise<void>((resolve) => (confirmed = resolve));
  },
};
const MOST_WAITING = 4 * 2 ** 20;
let waiting = 0;
let goOn: (() => void) | undefined;
const directly: Path = {
  async send(frame) {
    waiting += frame.length;
    tell({ type: 'frame', frame }, [frame.buffer]);
    while (waiting > MOST_WAITING) await new Promise<void>((resolve) => (goOn = resolve));
  },
};
let answered: ((sdp?: string) => void) | undefined;

onmessage = async ({ data }: MessageEvent<Order>) => {
  if (data.type === 'start') {
    relay = data.relay;
    return start(data.limit);
  }
  if (data.type === 'allow') return allow();
  if (data.type === 'answer') return answered?.(data.sdp);
  if (data.type === 'frame') return receive(data.frame, directly);
  if (data.type === 'sent') {
    waiting -= data.bytes;
    return goOn?.();
  }
  asking = undefined;
  if (data.type === 'refuse') return say({ type: 'refuse' });
  closeSession();
  say({ type: 'end' });
};

async function start(limit: number): Promise<void> {
  if (!navigator.gpu) return tell({ type: 'impossible', reason: 'This browser does not offer WebGPU to web pages.' });
  keepFirefoxLooking();
  withoutPointers();
  ({ used, peak } = limitMemory(limit));
  if (!(await init('webgpu')).includes('webgpu')) return tell({ type: 'impossible', reason: 'WebGPU found no GPU that it can use.' });
  defaultDevice('webgpu');
  const device = getWebGPUDevice();
  void device.lost.then(({ message }) => {
    tell({ type: 'impossible', reason: `The browser took the GPU away. Reload the page. ${message}` });
    socket?.close(4010, 'the browser took the GPU away, reload the page');
  });
  const { vendor, architecture, description } = device.adapterInfo ?? {}; // newer than WebGPU itself
  const gpu = description || [vendor, architecture].filter(Boolean).join(' ') || 'unknown GPU';
  facts = { gpu, browser: navigator.userAgent, limit, halfPrecision: device.features.has('shader-f16'), largestTensor: device.limits.maxStorageBufferBindingSize };
  tell({ type: 'ready', gpu, limit });
  connect();
}

const say = (message: object) => socket?.readyState === WebSocket.OPEN && socket.send(JSON.stringify(message));

function connect(): void {
  const address = new URL('tab', relay);
  address.protocol = address.protocol.replace('http', 'ws');
  const now = (socket = new WebSocket(address));
  now.binaryType = 'arraybuffer';
  // Without this, a quiet connection would be closed on the way
  const pulse = setInterval(() => now.readyState === WebSocket.OPEN && now.send('ping'), 45_000);
  now.onmessage = ({ data }) => data !== 'pong' && (typeof data === 'string' ? void hear(JSON.parse(data)) : receive(new Uint8Array(data), throughRelay));
  now.onclose = () => {
    clearInterval(pulse);
    clearTimeout(renewing);
    asking = undefined;
    closeSession();
    if (wait === 3000) tell({ type: 'offline' });
    setTimeout(connect, wait);
    wait = 3000;
  };
}

async function hear(news: { type: string; room: string; reason?: string; minutes: number; version: string; servers?: RTCIceServer[] } & Hello): Promise<void> {
  if (news.type === 'room') {
    secret = newSecret();
    tell({ type: 'code', code: news.room + secret, version: news.version });
    clearTimeout(renewing);
    renewing = setTimeout(() => say({ type: 'renew' }), news.minutes * 60_000);
  }
  if (news.type === 'asks') {
    const returning = news.place === again?.key;
    const known = returning ? again!.secret : asBytes(secret);
    if (!returning) secret = newSecret(); // the shown one works once
    let asker: Asker;
    try {
      asker = await openHello(news, known);
    } catch {
      return void say({ type: 'refuse', reason: 'the code is wrong' });
    }
    asking = { hello: news, secret: known, asker, servers: news.servers ?? [] };
    if (returning) return allow();
    tell({ type: 'asks', name: asker.name });
  }
  if (news.type === 'refused') {
    wait = 60_000;
    tell({ type: 'offline', reason: `The relay says: ${news.reason}.` });
  }
  if (news.type === 'gone') {
    asking = undefined;
    if (!session) tell({ type: 'disconnected' });
  }
  if (news.type === 'disconnected') session?.stop(); // it may come back for its tensors
}

async function allow(): Promise<void> {
  if (!asking) return;
  const { hello, secret: known, asker, servers } = asking;
  asking = undefined;
  const { public: own, cipher, next } = await accept(hello, known);
  again = { key: encode(crypto.getRandomValues(new Uint8Array(18))), secret: next };
  line = { cipher, collector: new Collector(2 ** 30), sending: Promise.resolve(), receiving: Promise.resolve(), path: throughRelay, confirms: asker.confirms };
  waiting = open = 0;
  session ??= new Session((progress) => {
    tell({ type: 'progress', progress, used: used() });
    send({ type: 'progress', ...progress, used: used() });
  });
  say({ type: 'allow', public: own, key: again.key });
  const answer = asker.offer ? await answerTo(asker.offer, servers) : undefined;
  send({ type: 'hello', ...facts, answer });
  tell({ type: 'connected', name: asker.name });
}

/** The page opens the other end of the direct line. */
function answerTo(offer: string, servers: RTCIceServer[]): Promise<string | undefined> {
  return new Promise((resolve) => {
    answered = resolve;
    setTimeout(resolve, 5000);
    tell({ type: 'offer', sdp: offer, servers });
  });
}

/** One after another, because every frame has a number. Answers take the way on which the question came. */
function receive(frame: Bytes, from: Path): void {
  const current = line;
  const working = session;
  if (!current || !working) return;
  if (frame.length === 1 && frame[0] === CONFIRMATION[0]) {
    open--;
    return confirmed?.();
  }
  current.receiving = current.receiving
    .then(async () => {
      const opened = await current.cipher.open(frame);
      if (line !== current) return;
      const message = current.collector.add(opened);
      current.path = from;
      void from.send(CONFIRMATION.slice());
      if (message) queue = queue.then(() => answer(message, working));
    })
    .catch(() => {
      if (line !== current) return;
      tell({ type: 'job', text: 'A message could not be read. The connection was ended.', failed: true });
      closeSession();
      say({ type: 'end' });
    });
}

function closeSession(): void {
  const old = session;
  session = line = again = undefined;
  tell({ type: 'hang up' });
  goOn?.();
  open = 0;
  confirmed?.();
  old?.stop();
  queue = queue.then(() => old?.close());
  if (old) tell({ type: 'disconnected' });
}

function send(header: object, tensors: Tensor[] = []): void {
  const current = line;
  if (!current) return;
  const message = pack(header, tensors);
  current.sending = current.sending.then(async () => {
    for (const frame of toFrames(message)) {
      const sealed = await current.cipher.seal(frame);
      if (line === current) await current.path.send(sealed);
    }
  });
}

async function answer(message: Uint8Array, current: Session): Promise<void> {
  if (current !== session) return; // ended on the page while this was waiting
  const { header, tensors } = unpack<Request & { free: number[]; label: string }>(message);
  const start = performance.now();
  try {
    current.free(header.free);
    if (header.type === 'program') giveBack(); // another job needs other sizes
    peak(); // forgets what was before
    const result = await current.answer(header, tensors);
    send({ type: 'done', used: used(), peak: peak(), ...result.header }, result.tensors);
    const seconds = `${((performance.now() - start) / 1000).toFixed(1)} s`;
    if (header.type === 'run' || header.type === 'loop') tell({ type: 'job', text: `${header.label}: ${seconds}` });
  } catch (error) {
    const text = (error as Error).message ?? String(error);
    tell({ type: 'job', text: `${header.label ?? header.type}: ${text}`, failed: true });
    send({ type: 'failed', error: text });
  }
}
