/** One line of numbers that grows. Shows the exact values under the pointer. */
export class Chart {
  #values: number[] = [];
  #pointer?: number;
  #drawn = false;
  constructor(
    svg: SVGSVGElement,
    text: HTMLElement,
  ) {
    this.#svg = svg;
    this.#text = text;
    svg.addEventListener('pointermove', (e) => ((this.#pointer = e.offsetX), this.#later()));
    svg.addEventListener('pointerleave', () => ((this.#pointer = undefined), this.#later()));
    new ResizeObserver(() => this.#later()).observe(svg);
  }
  #svg: SVGSVGElement;
  #text: HTMLElement;

  clear(): void {
    this.#values = [];
  }

  add(first: number, values: number[]): void {
    values.forEach((v, i) => (this.#values[first + i] = v));
    this.#later();
  }

  #later(): void {
    if (this.#drawn) return;
    this.#drawn = true;
    requestAnimationFrame(() => ((this.#drawn = false), this.#draw()));
  }

  #draw(): void {
    const { clientWidth: width, clientHeight: height } = this.#svg;
    const all = this.#values.filter(Number.isFinite);
    if (!width || !all.length) return;
    const [left, right, top, bottom] = [44, 8, 8, 24];
    const count = Math.max(2, this.#values.length);
    let low = Math.min(...sample(all));
    let high = Math.max(...sample(all));
    const step = nice((high - low || 1) / 4);
    low = Math.floor(low / step) * step;
    high = Math.max(low + step, Math.ceil(high / step) * step);
    const x = (i: number) => left + ((width - left - right) * i) / (count - 1);
    const y = (v: number) => top + ((height - top - bottom) * (high - v)) / (high - low);
    const digits = Math.max(0, -Math.floor(Math.log10(step)));
    let grid = '';
    for (let v = low; v <= high + step / 2; v += step) {
      grid += `<line x1="${left}" x2="${width - right}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/>`;
      grid += `<text x="${left - 8}" y="${y(v) + 4}" text-anchor="end">${v.toFixed(digits)}</text>`;
    }
    const gap = Math.max(1, nice(count / 5));
    for (let i = 0; i < count; i += gap) {
      if (x(i) < width - 20) grid += `<text x="${x(i)}" y="${height - 4}" text-anchor="${i ? 'middle' : 'start'}">${i.toLocaleString('en')}</text>`;
    }
    const every = Math.max(1, Math.floor(count / width));
    let line = '';
    this.#values.forEach((v, i) => {
      if (Number.isFinite(v) && (i % every === 0 || i === count - 1)) line += `${line ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`;
    });
    let mark = '';
    this.#text.textContent = '';
    if (this.#pointer !== undefined) {
      const i = Math.min(count - 1, Math.max(0, Math.round(((this.#pointer - left) * (count - 1)) / (width - left - right))));
      const v = this.#values[i];
      if (v !== undefined) {
        mark = `<line x1="${x(i)}" x2="${x(i)}" y1="${top}" y2="${height - bottom}" stroke="var(--axis)"/><circle cx="${x(i)}" cy="${y(v)}" r="5" fill="var(--blue)" stroke="var(--paper)" stroke-width="2"/>`;
        this.#text.textContent = `Step ${i.toLocaleString('en')}: ${v.toPrecision(5)}`;
      }
    }
    // Only numbers of our own get in here.
    this.#svg.innerHTML = `${grid}<path d="${line}" fill="none" stroke="var(--blue)" stroke-width="2" stroke-linejoin="round"/>${mark}`;
  }
}

const sample = (values: number[]) => values.filter((_, i) => i % Math.ceil(values.length / 20000) === 0);
const nice = (rough: number) => {
  const size = 10 ** Math.floor(Math.log10(rough));
  return (rough / size > 5 ? 10 : rough / size > 2 ? 5 : rough / size > 1 ? 2 : 1) * size;
};
