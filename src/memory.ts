/** Counts the GPU memory of this page, and refuses to take more than the limit. Call it before the first buffer. */
export function limitMemory(limit: number): { used(): number; peak(): number } {
  let used = 0;
  let peak = 0;
  const sizes = new WeakMap<GPUBuffer, number>();
  // jax-js forgets some small buffers without destroying them. The browser frees them some time later.
  const forgotten = new FinalizationRegistry<number>((size) => (used -= size));
  const { createBuffer } = GPUDevice.prototype;
  const { destroy } = GPUBuffer.prototype;
  GPUDevice.prototype.createBuffer = function (options) {
    if (used + options.size > limit) giveBack();
    if (used + options.size > limit) {
      throw new Error(`The job needs more than the ${Math.round(limit / 2 ** 20)} MB of GPU memory that this page may use.`);
    }
    const buffer = createBuffer.call(this, options);
    sizes.set(buffer, options.size);
    forgotten.register(buffer, options.size, buffer);
    used += options.size;
    peak = Math.max(peak, used);
    return buffer;
  };
  GPUBuffer.prototype.destroy = function () {
    used -= sizes.get(this) ?? 0;
    sizes.delete(this);
    forgotten.unregister(this);
    return destroy.call(this);
  };
  return {
    used: () => used,
    /** The most since the last time somebody asked. */
    peak() {
      const highest = peak;
      peak = used;
      return highest;
    },
  };
}

/** Gives back the memory that jax-js keeps for later. build.ts puts this function there. */
export const giveBack = () => (globalThis as { giveBackUnusedBuffers?: () => void }).giveBackUnusedBuffers?.();
