"""A small GPT in plain JAX, with its training step. Nothing in here knows about borrowgpu."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax


class Config(NamedTuple):
    vocabulary: int = 96
    context: int = 64
    width: int = 64
    heads: int = 4
    layers: int = 2
    half: bool = False  # calculates with 16 bits; the weights, norms and the loss keep 32


def init(key, c: Config):
    def normal(shape, scale=0.02):
        nonlocal key
        key, now = jax.random.split(key)
        return jax.random.normal(now, shape) * scale

    block = lambda: {
        "norm1": jnp.ones(c.width),
        "qkv": normal((c.width, 3 * c.width)),
        "out": normal((c.width, c.width), 0.02 / (2 * c.layers) ** 0.5),
        "norm2": jnp.ones(c.width),
        "up": normal((c.width, 4 * c.width)),
        "down": normal((4 * c.width, c.width), 0.02 / (2 * c.layers) ** 0.5),
    }
    return {
        "tokens": normal((c.vocabulary, c.width)),
        "positions": normal((c.context, c.width)),
        "blocks": [block() for _ in range(c.layers)],
        "norm": jnp.ones(c.width),
    }


def norm(x, scale):
    dtype, x = x.dtype, x.astype(jnp.float32)  # squares are too large for 16 bits
    x = x - x.mean(-1, keepdims=True)
    return (x / jnp.sqrt((x**2).mean(-1, keepdims=True) + 1e-5) * scale).astype(dtype)


def logits(params, tokens, c: Config):
    batch, length = tokens.shape
    if c.half:
        params = jax.tree.map(lambda x: x.astype(jnp.float16), params)
    x = params["tokens"][tokens] + params["positions"][:length]
    mask = jnp.tril(jnp.ones((length, length), bool))
    for p in params["blocks"]:
        q, k, v = jnp.split(norm(x, p["norm1"]) @ p["qkv"], 3, axis=-1)
        q, k, v = (a.reshape(batch, length, c.heads, -1).transpose(0, 2, 1, 3) for a in (q, k, v))
        scores = q @ k.transpose(0, 1, 3, 2) / q.shape[-1] ** 0.5
        weights = jax.nn.softmax(jnp.where(mask, scores, jnp.finfo(scores.dtype).min), axis=-1)
        x = x + (weights @ v).transpose(0, 2, 1, 3).reshape(batch, length, -1) @ p["out"]
        x = x + jax.nn.gelu(norm(x, p["norm2"]) @ p["up"]) @ p["down"]
    return (norm(x, params["norm"]) @ params["tokens"].T).astype(jnp.float32)


def loss(params, tokens, c: Config):
    guesses = logits(params, tokens[:, :-1], c)
    return optax.softmax_cross_entropy_with_integer_labels(guesses, tokens[:, 1:]).mean()


def optimizer(steps=1000, rate=1e-3):
    schedule = optax.warmup_cosine_decay_schedule(0.0, rate, min(50, steps // 10 + 1), steps)
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=0.01))


SCALE = 1024.0  # gradients can be too small for 16 bits, so everything is larger until they are 32 bits again


def make_step(c: Config, opt):
    def step(state, tokens):
        params, opt_state = state
        scale = SCALE if c.half else 1.0
        value, grads = jax.value_and_grad(lambda p: loss(p, tokens, c) * scale)(params)
        value, grads = value / scale, jax.tree.map(lambda g: g / scale, grads)
        updates, opt_state = opt.update(grads, opt_state, params)
        return (optax.apply_updates(params, updates), opt_state), value

    return step
