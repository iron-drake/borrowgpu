import type { News, Order } from './worker.ts';
import { Chart } from './chart.ts';
import { DirectLine } from './direct.ts';

const $ = <T extends Element = HTMLElement>(id: string) => document.getElementById(id) as unknown as T;
const worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' });
const order = (o: Order, transfer: Transferable[] = []) => worker.postMessage(o, transfer);
const direct = new DirectLine(order);
const chart = new Chart($<SVGSVGElement>('chart'), $('hover'));
const LIMIT = 3 * 2 ** 30;

let gpu = '';
let version = '';
let awake: WakeLockSentinel | undefined;
const show = (which?: 'pairing' | 'asking' | 'working') => {
  for (const id of ['pairing', 'asking', 'working']) $(id).hidden = id !== which;
};
const state = (text: string) => ($('state').textContent = text);

async function stayAwake(): Promise<void> {
  if (document.visibilityState === 'visible') awake = await navigator.wakeLock?.request('screen').catch(() => undefined);
}

let speeds: { step: number; at: number }[] = [];
worker.onmessage = ({ data }: MessageEvent<News>) => {
  if (data.type === 'offer') void direct.answer(data.sdp, data.servers);
  if (data.type === 'frame') direct.send(data.frame);
  if (data.type === 'hang up') direct.close();
  if (data.type === 'ready') state(`Ready: ${(gpu = data.gpu)}. Connecting…`);
  if (data.type === 'impossible') {
    show();
    state(data.reason);
  }
  if (data.type === 'code') {
    if (version && version !== data.version) return location.reload(); // there is a newer page
    version = data.version;
    $('code').textContent = data.code.match(/.{4}/g)!.join('-');
    if ($('working').hidden) show('pairing');
    state(`Nobody is connected. GPU: ${gpu}`);
  }
  if (data.type === 'asks') {
    $('who').textContent = data.name;
    show('asking');
    state('Somebody wants to connect.');
    document.title = '● Allow? – BorrowGPU';
  }
  if (data.type === 'connected') {
    show('working');
    state(`Connected with ${data.name}.`);
    document.title = 'Connected – BorrowGPU';
    void stayAwake();
  }
  if (data.type === 'disconnected') {
    void awake?.release();
    document.title = 'BorrowGPU – Lend your GPU';
    show('pairing');
  }
  if (data.type === 'offline') {
    state(`${data.reason ?? 'The connection was lost.'} Trying again…`);
    show();
  }
  if (data.type === 'job') {
    const line = document.createElement('li');
    line.textContent = data.text;
    line.classList.toggle('failed', !!data.failed);
    $('jobs').prepend(line);
    while ($('jobs').children.length > 30) $('jobs').lastChild!.remove();
  }
  if (data.type === 'progress') {
    const { step, steps, first, names, values } = data.progress;
    if (first === 0) {
      chart.clear();
      speeds = [];
    }
    speeds.push({ step, at: performance.now() });
    if (speeds.length > 20) speeds.shift();
    const [old, now] = [speeds[0]!, speeds.at(-1)!];
    $('step').textContent = `${step.toLocaleString('en')} / ${steps.toLocaleString('en')}`;
    if (now.step > old.step) $('speed').textContent = (((now.step - old.step) * 1000) / (now.at - old.at)).toPrecision(3);
    $('memory').textContent = `${Math.round(data.used / 2 ** 20).toLocaleString('en')} MB`;
    $('figure').hidden = !names.length;
    if (names.length && values.length) {
      $('label').textContent = names[0]!;
      $('caption').textContent = `${names[0]} per step`;
      $('value').textContent = values.at(-1)![0]!.toPrecision(4);
      chart.add(first, values.map((row) => row[0]!));
    }
  }
};
$('allow').onclick = () => order({ type: 'allow' });
$('refuse').onclick = () => order({ type: 'refuse' });
$('end').onclick = () => order({ type: 'end' });
document.addEventListener('visibilitychange', () => !$('working').hidden && void stayAwake());
// The relay that introduces the two sides. Without an address in the page, it is the one that handed the page out.
const relay = new URL(document.documentElement.dataset.relay || '.', location.href).href;
order({ type: 'start', limit: LIMIT, relay });
