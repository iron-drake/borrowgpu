"""Trains a small GPT on the GPU of a tab, letter by letter, and lets it write.

python examples/train.py text.txt [--code ABCD-EFGH --url https://…] [--size small|medium|large] [--steps 1000]
"""

import argparse
import time
from pathlib import Path

import gpt
import jax
import jax.numpy as jnp
import numpy as np

import borrowgpu

SIZES = {  # context, width, heads, layers, batch
    "tiny": (64, 64, 4, 2, 16),
    "small": (128, 192, 6, 4, 32),
    "medium": (256, 384, 6, 6, 32),
}


def make_loop(config, optimizer, batch):
    """Everything in here runs there: the whole text is there as well, and each step reads other places of it."""
    step = gpt.make_step(config, optimizer)

    def train(state, number, text, starts):
        places = starts[number % starts.shape[0]][:, None] + jnp.arange(config.context + 1)
        state, loss = step(state, text[places])
        return state, {"loss": loss}

    return train


def write(params, config, letters, length=300, warmth=0.8, seed=0):
    rng, tokens = np.random.default_rng(seed), np.zeros((1, config.context), np.int32)
    guess = jax.jit(lambda p, t, at: gpt.logits(p, t, config)[0, at])
    said = [letters.index("\n")]
    for _ in range(length):
        seen = said[-config.context :]
        tokens[0, : len(seen)] = seen
        chances = np.asarray(jax.nn.softmax(guess(params, tokens, len(seen) - 1) / warmth), np.float64)
        said.append(int(rng.choice(len(letters), p=chances / chances.sum())))
    return "".join(letters[t] for t in said)


def _check(state, number, a):
    return state @ a, {"corner": state[0, 0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("text", type=Path)
    parser.add_argument("--code")
    parser.add_argument("--url")
    parser.add_argument("--size", default="small", choices=SIZES)
    parser.add_argument("--batch", type=int, help="fewer examples per step need less memory")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--half", action="store_true", help="calculate with 16 bits, if the GPU can")
    parser.add_argument("--part", type=int, default=100, help="steps between saving")
    parser.add_argument("--check", action="store_true", help="measures the GPU after every part")
    parser.add_argument("--rate", type=float, default=1e-3)
    options = parser.parse_args()

    text = options.text.read_text()
    letters = sorted(set(text))
    tokens = np.array([letters.index(c) for c in text], np.int32)
    context, width, heads, layers, batch = SIZES[options.size]
    batch = options.batch or batch
    config = gpt.Config(len(letters), context, width, heads, layers, options.half)
    optimizer = gpt.optimizer(options.steps, options.rate)
    params = gpt.init(jax.random.key(0), config)
    print(f"{sum(x.size for x in jax.tree.leaves(params)):,} parameters")

    gpu = borrowgpu.connect(options.code, options.url, name="Claude, with a small GPT")
    print(gpu, gpu.facts)
    starts = np.random.default_rng(0).integers(0, len(tokens) - context - 1, (options.steps, batch)).astype(np.int32)

    def tell(news):
        print(f"step {news['step']:5}  loss {news['values']['loss'][-1]:.3f}  {news['milliseconds'] / 1000:6.1f} s", flush=True)

    # In parts, with the state saved after each. So a lost connection costs little: the same command continues.
    saved = Path(f"{options.text}.{options.size}.{options.steps}{".half" if options.half else ""}.npz")
    state, done, losses = (params, optimizer.init(params)), 0, []
    if saved.exists():
        with np.load(saved) as file:
            done, losses = int(file["done"]), file["losses"].tolist()
            state = jax.tree.unflatten(jax.tree.structure(state), [file[f"x{i}"] for i in range(len(jax.tree.leaves(state)))])
        print(f"continues after step {done}")
    loop = make_loop(config, optimizer, batch)
    state, tokens, starts = gpu.put((state, tokens, starts))
    while done < options.steps:
        part = min(options.part, options.steps - done)
        state, report = gpu.loop(loop, state, part, tokens, starts, first=done, label=f"GPT, {options.size}")
        done += part
        losses += report["loss"]
        speed = (part - 1) * batch * context / (gpu.last["milliseconds"] - gpu.last["firstStep"]) * 1000
        begin = time.time()
        np.savez(saved, done=done, losses=losses, **{f"x{i}": x for i, x in enumerate(jax.tree.leaves(gpu.get(state)))})
        memory = gpu.last["peak"] / 2**20
        print(f"step {done:5}  loss {np.mean(losses[-50:]):.3f}  {speed:7,.0f} tokens/s  {memory:,.0f} MB  saved in {time.time() - begin:.1f} s", flush=True)
        if options.check:
            a = gpu.put(np.eye(1024, dtype=np.float32))
            gpu.loop(_check, a, 150, a, label="speed check")
            print(f"            speed check: {(gpu.last['milliseconds'] - gpu.last['firstStep']) / 149:.2f} ms", flush=True)
    print(write(gpu.get(state[0]), config, letters))
    gpu.close()
