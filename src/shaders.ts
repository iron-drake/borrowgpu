/**
 * jax-js 0.1.30 adds numbers at computed places with a function that gets a pointer into the GPU's memory. Such pointers
 * are an optional part of WGSL that Firefox does not have. This writes the same loop where the function was called.
 */
export function withoutPointers(): void {
  const { createShaderModule } = GPUDevice.prototype;
  GPUDevice.prototype.createShaderModule = function (options) {
    return createShaderModule.call(this, { ...options, code: inline(options.code) });
  };
}

const HELPER = /fn atomic_add_f32\(address: ptr<storage, atomic<u32>, read_write>, value: f32\) \{[^]*?\n\}/;
const CALL = 'atomic_add_f32(&output[output_index], updates[global]);';

export function inline(code: string): string {
  if (!HELPER.test(code) || !code.includes(CALL)) return code;
  return code.replace(HELPER, '').replace(
    CALL,
    `let value = updates[global];
  var old_bits = atomicLoad(&output[output_index]);
  loop {
    let result = atomicCompareExchangeWeak(&output[output_index], old_bits, bitcast<u32>(bitcast<f32>(old_bits) + value));
    if (result.exchanged) { break; }
    old_bits = result.old_value;
  }`,
  );
}
