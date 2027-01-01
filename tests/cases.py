"""Functions to compare: each is computed by JAX here and by jax-js there."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

sys.path[:0] = [str(Path(__file__).parent.parent / p) for p in ("python", "examples")]
import digits  # noqa: E402
import galaxy  # noqa: E402
import gpt  # noqa: E402
import optax  # noqa: E402

rng = np.random.default_rng(0)
f = lambda *shape: rng.normal(size=shape).astype(np.float32)
i = lambda high, *shape: rng.integers(0, high, shape).astype(np.int32)
positive = lambda *shape: np.abs(f(*shape)) + 0.1

CASES: dict[str, tuple] = {}


def case(name, function, *args, tolerance=1e-5):
    CASES[name] = (function, args, 1, tolerance)


# One number in, one number out
x = np.concatenate([f(40), [0.0, -0.0, 1.0, -1.0, 20.0, -20.0]]).astype(np.float32)
for name in "neg exp sin cos tan tanh abs sign floor ceil expm1 logistic erf square cbrt is_finite".split():
    case(name, getattr(lax, name), x, tolerance=2e-5)
case("atan", lax.atan, x)
case("sinh cosh", lambda x: (jnp.sinh(x), jnp.cosh(x)), f(20), tolerance=2e-5)
case("erfc", lax.erfc, f(30), tolerance=2e-5)
for name in "log sqrt rsqrt log1p".split():
    case(name, getattr(lax, name), positive(40), tolerance=2e-5)
case("asin acos", lambda x: (jnp.arcsin(x), jnp.arccos(x)), np.linspace(-0.99, 0.99, 21, dtype=np.float32))
case("round", jnp.round, np.float32([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 0.3, 0.7, -0.7]))
case("infinities", lambda x: (x / 0, jnp.isfinite(x / 0), jnp.maximum(x, -jnp.inf)), np.float32([1, -1, 3]))
case("powers", lambda x: (x**2, x**3, x**-1, x**-2, x**7), positive(10))
case("pow", lambda x, y: x**y, positive(20), f(20), tolerance=2e-5)
case("atan2", jnp.arctan2, f(20), f(20))

# Two tensors, and mixed types
case("arithmetic", lambda a, b: (a + b, a - b, a * b, a / b, jnp.maximum(a, b), jnp.minimum(a, b)), f(4, 5), f(4, 5))
case("with numbers", lambda a: (a + 1, 2 - a, a * 3, 1 / a, a / 7, jnp.maximum(a, 0), 0.5 > a), f(4, 5))
case("comparisons", lambda a, b: (a < b, a <= b, a > b, a >= b, a == b, a != b), i(4, 30), i(4, 30))
case("whole numbers", lambda a, b: (a + b, a * b, a // b, a % b, lax.div(a, b), lax.rem(a, b)), i(99, 30) - 50, i(9, 30) + 1)
case("big whole numbers", lambda a: (a + 2_000_000_011, a * 48_271, a - 2**30), i(2**30, 30))
case("bits", lambda a, b: (a & b, a | b, a ^ b, ~a, a << 3, a >> 2), i(2**30, 30) - 2**29, i(2**30, 30))
case("unsigned", lambda a: (a * jnp.uint32(2654435761), a >> 5, lax.shift_right_logical(a, jnp.uint32(7)), a ^ jnp.uint32(0xFFFFFFFF)), i(2**30, 30).astype(np.uint32) * 3)
case("far shifts", lambda a, n: (a << 32, a >> 40, a >> n, a << n, lax.shift_right_logical(a, n), lax.shift_right_logical(a, 32)), i(2**30, 12) - 2**29, np.arange(26, 38, dtype=np.int32))
case("truth", lambda a, b: (a & b, a | b, a ^ b, ~a, a.any(0), a.all(1), a.sum()), f(5, 6) > 0, f(5, 6) > 0)
case("conversions", lambda a: (a.astype(jnp.int32), (a > 0).astype(jnp.float32), a.astype(jnp.int32) / 3), f(30) * 10)
case("bitcast", lambda a: lax.bitcast_convert_type(a, jnp.uint32), f(9))

# Shapes
case("reductions", lambda a: (a.sum(), a.sum(1), a.max((0, 2)), a.min(-1), a.mean(0), a.var(1), a[:, :, 0].prod(1)), f(3, 4, 5), tolerance=2e-5)
case("arg reductions", lambda a: (a.argmax(1), a.argmin(0), a.argmax()), f(6, 7))
case("shapes", lambda a: (a.reshape(4, -1), a.T, a[None], a.squeeze(1), jnp.moveaxis(a, 0, 2)), f(3, 1, 8))
case("joining", lambda a, b: (jnp.concatenate([a, b], 1), jnp.stack([a, a]), jnp.stack([a, a + 1], -1), *jnp.split(b, [1, 3], 1)), f(3, 2), f(3, 4))
case("taken apart", lambda a: (*jnp.unstack(a, axis=1), jnp.ravel(a, order="F")), f(3, 2, 4))
case("slices", lambda a: (a[1:3], a[:, -1], a[::2], a[::-1, 1:6:2], a[2]), f(6, 7))
case("padding", lambda a: (jnp.pad(a, 1), jnp.pad(a, ((0, 2), (1, 0)), constant_values=-3.0), lax.pad(a, 9.0, ((1, -1, 2), (-1, 0, 0)))), f(3, 4))
case("counting", lambda a: (jnp.arange(7) + a, jnp.eye(4), jnp.tril(jnp.ones((3, 3))), jnp.linspace(0, 1, 5)), f(1))
case("where", lambda a, b: (jnp.where(a > 0, a, b), jnp.where(a > 0, 0.0, 1.0), jnp.clip(a, -0.5, 0.5)), f(4, 4), f(4, 4))
case("running", lambda a: (jnp.cumsum(a, 1), jnp.cumprod(a, 0), lax.cummax(a, 1), lax.cummin(a, 0, reverse=True)), f(4, 6), tolerance=3e-5)
case("matrices", lambda a, b, c: (a @ b, jnp.einsum("bij,bkj->bik", c, c), jnp.tensordot(c, c, ((1, 2), (1, 2))), jnp.einsum("bij,jk->kbi", c, b)), f(3, 4), f(4, 5), f(2, 3, 4), tolerance=3e-5)
case("sorting", lambda a: (jnp.sort(a), jnp.argsort(a, 0), lax.top_k(a, 3), jnp.median(a)), f(5, 9))
case("constants", lambda a: a * np.arange(12, dtype=np.float32).reshape(3, 4) + np.ones(4, np.float32), f(3, 4))

# Computed places
table, at = f(7, 3), i(7, 2, 5)
case("embedding", lambda t, a: t[a], table, at)
case("embedding, outside", lambda t, a: (t.at[a].get(mode="fill", fill_value=5), t.at[a].get(mode="clip")), table, at + 4)
case("embedding, gradient", jax.grad(lambda t, a: (t[a] ** 2).sum()), table, at)
case("columns", lambda t, a: (t[:, a], jnp.take(t, a, axis=1)), f(4, 7), i(7, 5))
case("pairs", lambda t, a, b: (t[a, b], t[a, :, b]), f(6, 5, 4), i(6, 9), i(4, 9))
case("along", lambda t, a: jnp.take_along_axis(t, a, 1), f(6, 5), i(5, 6, 2))
case("along, gradient", jax.grad(lambda t, a: (jnp.take_along_axis(t, a, -1) ** 3).sum()), f(2, 6, 5), i(5, 2, 6, 1))
case("adding", lambda t, a, u: (t.at[a].add(u), t.at[a + 5].add(u, mode="drop"), t.at[:, 1].add(1.0)), table, i(7, 9), f(9, 3))
case("adding whole numbers", lambda a: jnp.zeros(8, jnp.int32).at[a].add(1), i(8, 50))
case("writing", lambda t, u: (t.at[jnp.array([5, 1, 3])].set(u, unique_indices=True), t.at[2].set(0.0), t.at[1:3].set(7.0)), table, f(3, 3))
case("dynamic slices", lambda t, n: (lax.dynamic_slice(t, (n, 1), (3, 2)), lax.dynamic_update_slice(t, jnp.ones((2, 2)), (n, n)), t[n]), table, np.int32(3))

# Loops, choices, nested functions
case("scan", lambda a: lax.scan(lambda s, v: (s * 0.5 + v, s.sum()), jnp.zeros(3), a), f(6, 3))
case("scan, reverse", lambda a: lax.scan(lambda s, v: (s * 0.5 + v, s), jnp.zeros(3), a, reverse=True), f(6, 3))
case("fixed loop", lambda a: lax.fori_loop(0, 5, lambda n, s: s * 1.1 + n, a), f(3))
case("choice", lambda n, a: (lax.cond(n > 2, jnp.sin, jnp.cos, a), lax.switch(n, [jnp.exp, jnp.tanh, jnp.negative, jnp.abs], a)), np.int32(3), f(4))
case("remat and vmap", jax.grad(lambda a: jax.checkpoint(jax.vmap(lambda v: jnp.tanh(v).sum() ** 2))(a).sum()), f(3, 4))
case("activations", lambda a: (jax.nn.relu(a), jax.nn.gelu(a), jax.nn.gelu(a, approximate=False), jax.nn.silu(a), jax.nn.softmax(a), jax.nn.logsumexp(a, 1)), f(4, 9), tolerance=2e-5)


# Random numbers
key, old = jax.random.key_data(jax.random.key(7)), jax.random.PRNGKey(3)
case("random bits", lambda k: (jax.random.bits(k, (3, 5)), jax.random.randint(k, (20,), 0, 10), jax.random.fold_in(k, 5)), old)
case("random numbers", lambda k: (jax.random.uniform(k, (4, 5)), jax.random.normal(k, (200,)), jax.random.bernoulli(k, 0.3, (40,))), old, tolerance=3e-5)
case("random choices", lambda k, x: (jax.random.categorical(k, x), jax.random.permutation(k, 9), jax.random.truncated_normal(k, -1, 1, (9,))), old, f(6, 8), tolerance=3e-5)


def typed_keys(seed, x):
    k = jax.random.key(seed)
    k1, k2 = jax.random.split(k)
    many = jax.random.split(k2, 6).reshape(2, 3)[1]
    dropped = jnp.where(jax.random.bernoulli(k1, 0.8, x.shape), x / 0.8, 0)
    walk, _ = lax.scan(lambda s, k: (s + jax.random.normal(k, s.shape), None), x[0], many)
    return dropped, jax.vmap(lambda k: jax.random.uniform(k, (2,)))(many), walk


case("typed keys", typed_keys, np.int32(42), f(4, 5), tolerance=3e-5)
case("erf_inv", lax.erf_inv, np.linspace(-0.9999, 0.9999, 41, dtype=np.float32), tolerance=2e-5)

# Pictures
image, kernel = f(2, 9, 8, 3), f(3, 3, 3, 4)
conv = lambda x, k, strides=(1, 1), padding="SAME", **o: lax.conv_general_dilated(x, k, strides, padding, dimension_numbers=("NHWC", "HWIO", "NHWC"), **o)
case("conv", lambda x, k: (conv(x, k), conv(x, k, (2, 2), "VALID"), conv(x, k, padding=((2, 0), (-1, 1)))), image, kernel, tolerance=5e-5)
case("conv, spread", lambda x, k: (conv(x, k, rhs_dilation=(2, 2)), conv(x, k, lhs_dilation=(2, 1), padding=((1, 1), (1, 1)))), image, kernel, tolerance=5e-5)
case("conv, groups", lambda x, k: conv(x, k, feature_group_count=3), image, f(3, 3, 1, 6), tolerance=5e-5)
case("conv, other orders", lambda x, k: (lax.conv(x, k, (1, 1), "SAME"), lax.conv_general_dilated(x[:, :, 0], k[:, :, 0], (1,), "SAME")), f(2, 3, 8, 9), f(5, 3, 3, 3), tolerance=5e-5)
case("conv, gradients", jax.grad(lambda x, k: (conv(x, k, (2, 2)) ** 2).sum(), (0, 1)), image, kernel, tolerance=2e-4)
case("conv, gradients with groups", jax.grad(lambda x, k: (conv(x, k, (2, 1), feature_group_count=3) ** 2).sum(), (0, 1)), image, f(3, 3, 1, 6), tolerance=2e-4)
window = lambda x, start, how, padding="VALID": lax.reduce_window(x, start, how, (1, 2, 3, 1), (1, 2, 2, 1), padding)
case("pooling", lambda x: (window(x, -jnp.inf, lax.max), window(x, jnp.inf, lax.min, "SAME"), window(x, 0.0, lax.add, "SAME") / 6), image)
case("pooling, gradients", jax.grad(lambda x: (window(x, -jnp.inf, lax.max, "SAME") ** 2).sum() + (window(x, 0.0, lax.add) ** 3).sum()), image, tolerance=2e-4)

def gpt_case(config, rounds, batch, **options):
    optimizer = gpt.optimizer(**options)
    params = gpt.init(jax.random.key(0), config)
    line = np.arange(4096) * 7 % 13 + np.arange(4096) // 5 % 7  # something that can be learned
    starts = rng.integers(0, 4000 - config.context, batch)
    tokens = np.stack([line[s : s + config.context + 1] for s in starts]).astype(np.int32)
    return gpt.make_step(config, optimizer), ((params, optimizer.init(params)), tokens), rounds, 2e-3


CASES["gpt, one step"] = (*gpt_case(gpt.Config(32, 16, 32, 4, 2), 1, 4)[:2], 1, 1e-4)
CASES["gpt, 60 steps"] = gpt_case(gpt.Config(32, 16, 32, 4, 2), 60, 8, steps=60, rate=3e-3)

half = lambda x: x.astype(jnp.float16)
case("half precision", lambda a, b, t: ((half(a) @ half(b)).astype(jnp.float32), jax.nn.softmax(half(a)).astype(jnp.float32), half(a)), f(4, 5), f(5, 3), table, tolerance=2e-3)
CASES["gpt with 16 bits, one step"] = (*gpt_case(gpt.Config(32, 16, 32, 4, 2, True), 1, 4)[:2], 1, 4e-3)
CASES["gpt with 16 bits, 5 steps"] = (*gpt_case(gpt.Config(32, 8, 16, 2, 1, True), 5, 2, steps=60, rate=3e-3)[:3], 1e-2)

adam = optax.adamw(1e-3)
network = digits.init(jax.random.key(0))
pictures = digits.pack(rng.integers(0, 256, (40, 28, 28)).astype(np.uint8))
case("digits, one step", digits.make_step(adam, 8), (network, adam.init(network)), np.int32(3), pictures, i(10, 40), jax.random.key_data(jax.random.key(5)), tolerance=5e-4)  # Adam divides by gradients of almost zero
places, speeds, masses = galaxy.start(64)
case("galaxies, one step", galaxy.step, (places, speeds, np.zeros_like(places)), np.int32(0), masses, np.float32(0.01), tolerance=1e-4)
