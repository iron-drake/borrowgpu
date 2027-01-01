"""How fast is the GPU of the tab? python examples/speed.py [code url]"""

import sys
import time

import numpy as np

import borrowgpu

gpu = borrowgpu.connect(*sys.argv[1:3], name="Claude, speed test") if len(sys.argv) > 2 else borrowgpu.connect()
print(gpu.facts, flush=True)
trips = []
for _ in range(10):
    begin = time.perf_counter()
    gpu.put(1.0)
    trips.append(time.perf_counter() - begin)
print(f"there and back: {sorted(trips)[5] * 1000:.0f} ms")
data = np.random.default_rng(0).normal(size=(4 * 2**20 // 4 * 4,)).astype(np.float32)
begin = time.perf_counter()
there = gpu.put(data)
middle = time.perf_counter()
same = np.array_equal(gpu.get(there), data)
print(f"16 MB there {middle - begin:.1f} s, back {time.perf_counter() - middle:.1f} s, same: {same}", flush=True)
for size in (512, 1024, 2048):
    a = gpu.put(np.random.default_rng(1).normal(size=(size, size)).astype(np.float32) / size**0.5)
    step = lambda s, n, a: (s @ a, {"size": (s[0, 0])})
    rounds = {512: 400, 1024: 200, 2048: 60}[size]
    gpu.loop(step, a, rounds, a, label=f"matrices of {size}")
    each = (gpu.last["milliseconds"] - gpu.last["firstStep"]) / (rounds - 1)
    print(f"{size} x {size}: {each:.2f} ms, {2 * size**3 / each / 1e6:,.0f} GFLOP/s", flush=True)
gpu.close()
