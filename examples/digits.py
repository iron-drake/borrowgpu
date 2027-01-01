"""Learns to read handwritten digits (MNIST) with a small convolutional network, on the GPU of a tab.

python examples/digits.py [--code … --url …] [--steps 1500]
"""

import argparse
import urllib.request
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax

DATA = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def init(key):
    a, b, c, d = jax.random.split(key, 4)
    he = jax.nn.initializers.he_normal()
    return {
        "conv1": he(a, (3, 3, 1, 32)), "conv2": he(b, (3, 3, 32, 64)),
        "dense1": he(c, (7 * 7 * 64, 128)), "dense2": he(d, (128, 10)), "bias": [jnp.zeros(n) for n in (32, 64, 128, 10)],
    }  # fmt: skip


def network(p, x, key=None):
    """`x`: pictures of 28 x 28 with numbers from 0 to 1. With a key, dropout is on."""
    conv = lambda x, k: lax.conv_general_dilated(x, k, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC"))
    pool = lambda x: lax.reduce_window(x, -jnp.inf, lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID")
    x = pool(jax.nn.relu(conv(x[..., None], p["conv1"]) + p["bias"][0]))
    x = pool(jax.nn.relu(conv(x, p["conv2"]) + p["bias"][1]))
    x = jax.nn.relu(x.reshape(x.shape[0], -1) @ p["dense1"] + p["bias"][2])
    if key is not None:
        x = jnp.where(jax.random.bernoulli(key, 0.6, x.shape), x / 0.6, 0)
    return x @ p["dense2"] + p["bias"][3]


def pack(pictures):
    """Four points of a picture in one whole number: a quarter of the data to send."""
    return np.ascontiguousarray(pictures).reshape(len(pictures), -1).view(np.uint32)


def unpack(numbers):
    points = (numbers[..., None] >> jnp.array([0, 8, 16, 24], jnp.uint32)) & 255
    return points.reshape(-1, 28, 28).astype(jnp.float32) / 255


def make_step(optimizer, batch):
    def learn(state, number, pictures, digits, key):
        params, rest = state
        choose, drop = jax.random.split(jax.random.fold_in(key, number))
        at = jax.random.randint(choose, (batch,), 0, pictures.shape[0])
        x, y = unpack(pictures[at]), digits[at]

        def loss(p):
            guesses = network(p, x, drop)
            return optax.softmax_cross_entropy_with_integer_labels(guesses, y).mean(), guesses

        (value, guesses), grads = jax.value_and_grad(loss, has_aux=True)(params)
        updates, rest = optimizer.update(grads, rest, params)
        return (optax.apply_updates(params, updates), rest), {"loss": value, "right": (guesses.argmax(-1) == y).mean()}

    return learn


def count_right(params, pictures, digits):
    return (network(params, unpack(pictures)).argmax(-1) == digits).sum()


def digits_data():
    """60,000 pictures with their digits to learn from, and 10,000 others."""
    file = Path("data/mnist.npz")
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(DATA, file)
    with np.load(file) as data:
        return [data[k] for k in ("x_train", "y_train", "x_test", "y_test")]


if __name__ == "__main__":
    import borrowgpu

    parser = argparse.ArgumentParser()
    parser.add_argument("--code")
    parser.add_argument("--url")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=128)
    options = parser.parse_args()

    pictures, digits, test_pictures, test_digits = digits_data()

    gpu = borrowgpu.connect(options.code, options.url, name="BorrowGPU example: digits")
    print(gpu)
    optimizer = optax.adamw(optax.cosine_decay_schedule(1e-3, options.steps))
    params = init(jax.random.key(0))
    state, report = gpu.loop(
        make_step(optimizer, options.batch), (params, optimizer.init(params)), options.steps,
        pack(pictures), digits.astype(np.int32), jax.random.key(1), label="Digits",
    )  # fmt: skip
    seconds = gpu.last["milliseconds"] / 1000
    print(f"{options.steps} steps in {seconds:.1f} s, {options.steps * options.batch / seconds:,.0f} pictures per second")
    right = 0
    for at in range(0, len(test_digits), 1000):  # pictures it has never seen
        right += int(gpu.get(gpu.run(count_right, state[0], pack(test_pictures[at : at + 1000]), test_digits[at : at + 1000].astype(np.int32))))
    print(f"{right / len(test_digits):.2%} of {len(test_digits):,} new digits right")
    gpu.close()
