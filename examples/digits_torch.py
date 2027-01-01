"""The same as digits.py, with a model in PyTorch: reads handwritten digits after a minute of training in a tab.

pip install torch, pip install git+https://github.com/google/torchax, then python examples/digits_torch.py [--code …]
"""

import argparse

import borrowgpu
import numpy as np
import optax
import torch
import torch.nn.functional as F
from borrowgpu.torch import load, training
from digits import digits_data
from torch import nn

model = nn.Sequential(  # ordinary PyTorch
    nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(7 * 7 * 64, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 10),
)  # fmt: skip

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--code")
    parser.add_argument("--url")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--pictures", type=int, default=20_000, help="how many of the 60,000 to send: 3 MB for each 1,000")
    options = parser.parse_args()
    pictures, digits, new_pictures, new_digits = digits_data()
    points = lambda x: (x[:, None] / 255).astype(np.float32)

    gpu = borrowgpu.connect(options.code, options.url, name="BorrowGPU example: digits with PyTorch")
    print(gpu)
    state, step = training(model, F.cross_entropy, optax.adamw(optax.cosine_decay_schedule(1e-3, options.steps)), batch=128)
    state, report = gpu.loop(step, state, options.steps, points(pictures[: options.pictures]), digits[: options.pictures].astype(np.int32), label="Digits with PyTorch")
    print(f"{options.steps} steps in {gpu.last['milliseconds'] / 1000:.1f} s, loss {report['loss'][0]:.3f} -> {np.mean(report['loss'][-50:]):.3f}")

    load(model, gpu.get(state))  # back in PyTorch, on this computer
    model.eval()
    with torch.no_grad():
        right = sum((model(torch.from_numpy(points(new_pictures[i : i + 1000]))).argmax(1).numpy() == new_digits[i : i + 1000]).sum() for i in range(0, 10_000, 1000))
    print(f"{right / 10_000:.2%} of 10,000 new digits right")
    gpu.close()
