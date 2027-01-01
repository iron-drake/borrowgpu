"""Turns a JAX function into a program for the browser: a flat list of simple operations on tensors.

JAX records the function, gradients and optimizer included. Nested calls are written out, loops with a known length are
unrolled, and the less common operations are expressed with simpler ones. So the browser has to know only a short list.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.extend import core

DTYPES = {"float32", "float16", "int32", "uint32", "bool"}
LONGEST_LOOP = 1024
VERSION = 1
LARGEST_FORMULA = 200
# The results of these are always stored
STORED = {"store", "dot", "conv", "take", "scatter_add", "sort", "argsort", "reduce_sum", "reduce_max", "reduce_min", "reduce_prod", "reduce_and", "reduce_or", "argmax", "argmin"}


class Unsupported(Exception):
    """The function uses something that cannot be translated."""


@dataclass
class Program:
    inputs: list[dict]
    operations: list[dict]
    outputs: list[Any]
    constants: list[np.ndarray]
    in_tree: Any = None
    out_tree: Any = None
    out_types: list[dict] = field(default_factory=list)

    def header(self) -> dict:
        """Everything but the numbers of the constants."""
        return {
            "version": VERSION,
            "inputs": self.inputs,
            "constants": [type_of(c) for c in self.constants],
            "operations": self.operations,
            "outputs": self.outputs,
            "outputTypes": self.out_types,
        }


def record(f: Callable, *args) -> Program:
    """Records `f` for arguments of these shapes and types. Arrays, or anything else with `shape` and `dtype`, will do."""
    abstract = lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype) if hasattr(x, "shape") else jnp.asarray(x)
    args = jax.tree.map(abstract, args)
    closed, out_shape = jax.make_jaxpr(f, return_shape=True)(*args)
    leaves, in_tree = jax.tree.flatten(args)
    recorder = Recorder()
    values = [recorder.input(v.aval) for v in closed.jaxpr.invars]
    assert len(values) == len(leaves)
    constants = [recorder.constant(c) for c in closed.consts]
    outputs = recorder.run(closed.jaxpr, constants, values)
    return Program(
        inputs=recorder.inputs,
        operations=without_unused(recorder.operations, outputs),
        outputs=outputs,
        constants=recorder.constants,
        in_tree=in_tree,
        out_tree=jax.tree.structure(out_shape),
        out_types=[type_of(v.aval) for v in closed.jaxpr.outvars],
    )


def is_key(x) -> bool:
    return hasattr(x, "dtype") and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)


def raw(x):
    """Keys for random numbers are an opaque type of JAX. In here, a key is two whole numbers."""
    if getattr(x, "dtype", None) == jax.dtypes.float0:  # JAX's sign for "no gradient", nobody calculates with it
        return jax.ShapeDtypeStruct(x.shape, bool)
    if not is_key(x):
        return x
    if x.dtype._impl.name != "threefry2x32":
        raise Unsupported(f"random numbers of the kind {x.dtype._impl.name}; only threefry2x32, the normal one, works")
    return jax.ShapeDtypeStruct((*x.shape, 2), np.uint32)


def type_of(x) -> dict:
    x = raw(x)
    name = np.dtype(x.dtype).name
    if name not in DTYPES:
        raise Unsupported(f"numbers of the type {name} do not exist in the browser")
    return {"shape": [int(n) for n in x.shape], "dtype": name}


def without_unused(operations: list[dict], outputs: list) -> list[dict]:
    needed = {o for o in outputs if isinstance(o, int)}
    kept = []
    for op in reversed(operations):
        if needed.intersection(op["out"]):
            kept.append(op)
            needed.update(i for i in op["in"] if isinstance(i, int))
    return kept[::-1]


# Written the same in the browser. The names are those of JAX.
SAME = set(
    "neg exp log sqrt sin cos tan tanh asin atan abs sign floor ceil not is_finite erf erfc expm1 log1p logistic "
    "add sub mul div max min rem pow atan2 and or xor "
    "eq ne lt le gt ge".split()
)
SAME_AS_INPUT = {"copy", "copy_p", "stop_gradient", "optimization_barrier", "sharding_constraint"}
REDUCTIONS = {"reduce_sum", "reduce_max", "reduce_min", "reduce_prod", "reduce_and", "reduce_or"}
CALLS = {
    "jit": "jaxpr", "pjit": "jaxpr", "closed_call": "call_jaxpr", "core_call": "call_jaxpr", "checkpoint": "jaxpr",
    "remat2": "jaxpr", "remat": "jaxpr", "custom_jvp_call": "call_jaxpr", "custom_vjp_call": "call_jaxpr",
    "custom_vjp_call_jaxpr": "fun_jaxpr", "custom_lin": "call_jaxpr",
}  # fmt: skip

# Written with simpler operations. JAX records these replacements, too.
REPLACED: dict[str, Callable] = {
    "add_any": lambda x, y: x + y,
    "square": lambda x: x * x,
    "one_minus_square": lambda x: 1 - x * x,
    "rsqrt": lambda x: 1 / lax.sqrt(x),
    "cbrt": lambda x: lax.sign(x) * lax.pow(lax.abs(x), jnp.asarray(1 / 3, x.dtype)),
    "acos": lambda x: jnp.asarray(math.pi / 2, x.dtype) - lax.asin(x),
    "sinh": lambda x: (lax.exp(x) - lax.exp(-x)) / 2,
    "cosh": lambda x: (lax.exp(x) + lax.exp(-x)) / 2,
    "round": lambda x, rounding_method: _round(x, rounding_method),
    "clamp": lambda low, x, high: lax.min(lax.max(x, low), high),
    "integer_pow": lambda x, y: _integer_pow(x, y),
    "cumsum": lambda x, axis, reverse: _cumulative(x, axis, reverse, jnp.sum, 0),
    "cumprod": lambda x, axis, reverse: _cumulative(x, axis, reverse, jnp.prod, 1),
    "cummax": lambda x, axis, reverse: _cumulative(x, axis, reverse, jnp.max, _extreme(x.dtype, lowest=True)),
    "cummin": lambda x, axis, reverse: _cumulative(x, axis, reverse, jnp.min, _extreme(x.dtype, lowest=False)),
}


def _extreme(dtype, lowest: bool):
    if jnp.issubdtype(dtype, jnp.floating):
        return -jnp.inf if lowest else jnp.inf
    return jnp.iinfo(dtype).min if lowest else jnp.iinfo(dtype).max


def _cumulative(x, axis, reverse, reduce, neutral):
    """Quadratic, but that hardly matters on a GPU for the lengths in question."""
    n = x.shape[axis]
    rows, columns = jnp.arange(n)[:, None], jnp.arange(n)[None, :]
    seen = (columns >= rows) if reverse else (columns <= rows)
    last = jnp.moveaxis(x, axis, -1)[..., None, :]
    return jnp.moveaxis(reduce(jnp.where(seen, last, jnp.asarray(neutral, x.dtype)), axis=-1), -1, axis).astype(x.dtype)


def _integer_pow(x, y):
    if y < 0:
        return 1 / _integer_pow(x, -y)
    result = None
    while y:
        if y & 1:
            result = x if result is None else result * x
        x, y = x * x, y >> 1
    return jnp.ones_like(x) if result is None else result


def _round(x, method):
    if method == lax.RoundingMethod.AWAY_FROM_ZERO:
        return lax.sign(x) * lax.floor(lax.abs(x) + jnp.asarray(0.5, x.dtype))
    low = lax.floor(x)
    rest = x - low
    odd = low - 2 * lax.floor(low / 2)
    return jnp.where(rest > 0.5, low + 1, jnp.where(rest < 0.5, low, low + odd))


def _erf_inv(x):
    """By Mike Giles, "Approximating the erfinv function". JAX uses the same numbers."""
    w = -jnp.log((1 - x) * (1 + x))
    near = jnp.polyval(jnp.array(GILES_NEAR, x.dtype), w - 2.5)
    far = jnp.polyval(jnp.array(GILES_FAR, x.dtype), jnp.sqrt(jnp.maximum(w, 5)) - 3)
    inside = jnp.where(w < 5, near, far) * x
    return jnp.where(jnp.abs(x) == 1, x * jnp.inf, inside)


GILES_NEAR = [2.81022636e-08, 3.43273939e-07, -3.5233877e-06, -4.39150654e-06, 0.00021858087, -0.00125372503, -0.00417768164, 0.246640727, 1.50140941]
GILES_FAR = [-0.000200214257, 0.000100950558, 0.00134934322, -0.00367342844, 0.00573950773, -0.0076224613, 0.00943887047, 1.00167406, 2.83297682]
REPLACED["erf_inv"] = _erf_inv


def _nextafter(x, y):
    """The neighbor of x on the way to y, by counting its bits up or down."""
    bits = lax.bitcast_convert_type(x, jnp.int32)
    near = lax.bitcast_convert_type(jnp.where((y > x) == (x > 0), bits + 1, bits - 1), jnp.float32)
    tiny = jnp.asarray(np.finfo(np.float32).smallest_subnormal)
    return jnp.where(x == y, y, jnp.where(x == 0, jnp.where(y > 0, tiny, -tiny), near))


REPLACED["nextafter"] = _nextafter


def _windows(x, fill, sizes, strides, padding, base_dilation, window_dilation):
    """Every window of a pooling in a row: the places in front, then the numbers of the window."""
    config = [(low, high, d - 1) for (low, high), d in zip(padding, base_dilation)]
    if any(c != (0, 0, 0) for c in config):
        x = lax.pad(x, jnp.asarray(fill, x.dtype), config)
    places = [(n - (size - 1) * d - 1) // stride + 1 for n, size, stride, d in zip(x.shape, sizes, strides, window_dilation)]
    for axis, (size, stride, d) in enumerate(zip(sizes, strides, window_dilation)):
        at = np.arange(places[axis])[:, None] * stride + np.arange(size)[None, :] * d
        x = jnp.moveaxis(x, axis, 0)[jnp.asarray(at, jnp.int32)]  # place, number in the window, the other axes
        x = jnp.moveaxis(jnp.moveaxis(x, 1, -1), 0, axis)  # the numbers of the window go to the end
    return x.reshape(*places, -1)


def _pool(reduce, fill):
    def pool(x, window_dimensions, window_strides, padding, base_dilation, window_dilation):
        neutral = fill(x.dtype)
        return reduce(_windows(x, neutral, window_dimensions, window_strides, padding, base_dilation, window_dilation), axis=-1).astype(x.dtype)

    return pool


def _select_and_scatter_add(source, x, select_prim, window_dimensions, window_strides, padding):
    """The gradient of a pooling by the largest or smallest number: it goes to where that number was."""
    ones = (1,) * x.ndim
    window = (window_dimensions, window_strides, padding, ones, ones)
    largest = select_prim.name in ("ge", "gt")
    numbers = _windows(x, _extreme(x.dtype, lowest=largest), *window)
    which = (jnp.argmax if largest else jnp.argmin)(numbers, axis=-1)
    flat = jnp.arange(x.size, dtype=jnp.int32).reshape(x.shape)
    at = jnp.take_along_axis(_windows(flat, x.size, *window), which[..., None], axis=-1, mode="clip")
    return jnp.zeros(x.size + 1, x.dtype).at[at.reshape(-1)].add(source.reshape(-1), mode="promise_in_bounds")[:-1].reshape(x.shape)


REPLACED |= {
    "reduce_window_max": _pool(jnp.max, lambda t: _extreme(t, lowest=True)),
    "reduce_window_min": _pool(jnp.min, lambda t: _extreme(t, lowest=False)),
    "reduce_window_sum": _pool(jnp.sum, lambda t: 0),
    "select_and_scatter_add": _select_and_scatter_add,
}

def _threefry(k1, k2, x1, x2):
    """Threefry 2x32 with 20 rounds: JAX makes all random numbers with it. Only whole numbers, so they are exactly the same."""
    number = lambda n: jnp.asarray(n, jnp.uint32)
    keys = [k1, k2, k1 ^ k2 ^ number(0x1BD11BDA)]
    x1, x2 = x1 + k1, x2 + k2
    for group in range(5):
        for turn in ((13, 15, 26, 6), (17, 29, 16, 24))[group % 2]:
            x1 = x1 + x2
            x2 = ((x2 << number(turn)) | (x2 >> number(32 - turn))) ^ x1
        x1, x2 = x1 + keys[(group + 1) % 3], x2 + keys[(group + 2) % 3] + number(group + 1)
    return x1, x2


REPLACED["threefry2x32"] = _threefry


@functools.cache
def _kind():
    """How JAX makes keys and numbers."""
    with jax.ensure_compile_time_eval():  # otherwise this would be recorded as well
        return jax.random.key(0).dtype._impl


def _count_in_two(shape, **_):
    """0, 1, 2, … in the given shape, as numbers of 64 bits in two parts."""
    size = math.prod(shape)
    if size >= 2**31:
        raise Unsupported("so many random numbers at once")
    low = jnp.arange(size, dtype=jnp.uint32).reshape(shape)
    return jnp.zeros_like(low), low


def _polynomial(x, *factors):
    result = jnp.broadcast_to(factors[-1], x.shape)
    for factor in reversed(factors[:-1]):
        result = result * x + factor
    return result


REPLACED |= {"iota_2x32_shape": _count_in_two, "polynomial": _polynomial}


def _bits(key, bit_width, shape, **_):
    return _for_each(lambda k: _kind().random_bits(k, bit_width, tuple(shape)), 1)(key)


RANDOM: dict[str, Callable] = {
    "random_wrap": lambda x, **_: x,
    "random_unwrap": lambda key, **_: key,
    "random_seed": lambda seeds, **_: _for_each(_kind().seed, 0)(seeds),
    "random_split": lambda key, shape, **_: _for_each(lambda k: _kind().split(k, tuple(shape)), 1)(key),
    "random_fold_in": lambda key, data, **_: _for_each(_kind().fold_in, 1, 0)(key, data),
    "random_bits": _bits,
}


def _for_each(f, *ranks):
    """For many keys at once: `ranks` says how many axes one argument has."""

    def g(*xs):
        rows = max(x.ndim - r for x, r in zip(xs, ranks))
        h = f
        for _ in range(rows):
            h = jax.vmap(h)
        return h(*xs)

    return g


class Recorder:
    def __init__(self):
        self.inputs: list[dict] = []
        self.constants: list[np.ndarray] = []
        self.operations: list[dict] = []
        self.count = 0
        self.types: dict[int, dict] = {}
        self.sizes: dict[int, int] = {}  # operations in the formula for a value

    def new(self, kind: dict) -> int:
        self.count += 1
        self.types[self.count - 1] = kind
        return self.count - 1

    def input(self, aval) -> int:
        kind = type_of(aval)
        name = self.new(kind)
        self.inputs.append({"id": name, **kind})
        return name

    def constant(self, value):
        value = np.asarray(jax.random.key_data(value) if is_key(value) else value)
        if value.dtype == jax.dtypes.float0:
            value = np.zeros(value.shape, bool)
        type_of(value)
        if value.ndim == 0:
            return literal(value)
        name = self.new(type_of(value))
        self.operations.append({"op": "constant", "in": [], "out": [name], "number": len(self.constants)})
        self.constants.append(value)
        return name

    def emit(self, op: str, inputs: list, aval_or_type, **params) -> int:
        kind = aval_or_type if isinstance(aval_or_type, dict) else type_of(aval_or_type)
        name = self.new(kind)
        self.operations.append({"op": op, "in": inputs, "out": [name], **params, **kind})
        # jax-js merges operations into one formula, and copies what is used twice. In some code, such as that for random
        # numbers, the formula would double with every line. So now and then a result is stored.
        size = 1 if op in STORED else 1 + sum(self.sizes.get(i, 0) for i in inputs if isinstance(i, int))
        self.sizes[name] = size
        if size > LARGEST_FORMULA:
            return self.emit("store", [name], kind)
        return name

    def run(self, jaxpr, constants: list, inputs: list) -> list:
        """Writes out what this jaxpr does, and returns the names of its results."""
        known = dict(zip(jaxpr.constvars, constants, strict=True)) | dict(zip(jaxpr.invars, inputs, strict=True))
        read = lambda v: literal(v.val, v.aval.dtype) if isinstance(v, core.Literal) else known[v]
        for eqn in jaxpr.eqns:
            if all(type(v).__name__ == "DropVar" for v in eqn.outvars):
                continue
            try:
                results = self.translate(eqn, [read(v) for v in eqn.invars])
            except Unsupported as error:
                if not getattr(error, "placed", False):
                    error = Unsupported(f"{error}\n  in: {where(eqn)}")
                    error.placed = True
                raise error from None
            known.update(zip(eqn.outvars, results, strict=True))
        return [read(v) for v in jaxpr.outvars]

    def call(self, closed, inputs: list) -> list:
        if hasattr(closed, "jaxpr"):
            return self.run(closed.jaxpr, [self.constant(c) for c in closed.consts], inputs)
        return self.run(closed, [], inputs)

    def replace(self, f: Callable, avals: list, inputs: list) -> list:
        """Records another function in place of an operation."""
        return self.call(jax.make_jaxpr(f)(*[jax.ShapeDtypeStruct(a.shape, a.dtype) for a in avals]), inputs)

    def translate(self, eqn, inputs: list) -> list:
        name, p = eqn.primitive.name, eqn.params
        keys = [is_key(v.aval) for v in eqn.invars]
        avals = [raw(v.aval) for v in eqn.invars]
        out = raw(eqn.outvars[0].aval) if eqn.outvars else None
        if name in RANDOM:
            return self.replace(lambda *xs: RANDOM[name](*xs, **p), avals, inputs)
        if any(keys) and name not in CALLS and name not in ("scan", "cond"):
            # Shapes of keys: the same operation on both numbers of every key
            axes = [-1 if k else None for k in keys]
            both = jax.vmap(lambda *xs: eqn.primitive.bind(*xs, **p), in_axes=axes, out_axes=-1)
            return self.replace(both, avals, inputs)
        one = lambda op, **params: [self.emit(op, inputs, out, **params)]

        if name in SAME:
            return one(name)
        if name in SAME_AS_INPUT:
            return inputs
        if name in CALLS and CALLS[name] in p:
            return self.call(p[CALLS[name]], inputs)
        if name in REPLACED:
            keep = {k: v for k, v in p.items() if k not in ("out_sharding", "accuracy")}
            return self.replace(lambda *xs: REPLACED[name](*xs, **keep), avals, inputs)
        if name in REDUCTIONS:
            return one(name, axes=ints(p["axes"]))
        handler = getattr(self, "do_" + name.replace("-", "_"), None)
        if handler is None:
            raise Unsupported(f"the operation {name} is not supported yet")
        return handler(eqn, p, inputs, avals, one)

    def do_shift_left(self, eqn, p, inputs, avals, one):
        """GPUs only look at the last five bits of the distance. In JAX, nothing is left after 32."""
        name, (x, by), out = eqn.primitive.name, inputs, eqn.outvars[0].aval
        if isinstance(by, dict):
            if 0 <= by["value"] < 32:
                return one(name)
            by = literal(np.asarray(31, avals[1].dtype))
            return [self.emit(name, [x, by], out)] if "arith" in name else [self.emit("broadcast", [literal(np.zeros((), out.dtype))], out, axes=[])]
        kind = {**type_of(avals[1])}
        most = self.emit("min", [by, literal(np.asarray(31, avals[1].dtype))], kind)
        moved = self.emit(name, [x, most], out)
        if "arith" in name:
            return [moved]
        fits = self.emit("le", [by, literal(np.asarray(31, avals[1].dtype))], {**kind, "dtype": "bool"})
        return [self.emit("where", [fits, moved, literal(np.zeros((), out.dtype))], out)]

    do_shift_right_logical = do_shift_right_arithmetic = do_shift_left

    # Shapes

    def do_broadcast_in_dim(self, eqn, p, inputs, avals, one):
        return one("broadcast", axes=ints(p["broadcast_dimensions"]))

    def do_reshape(self, eqn, p, inputs, avals, one):
        if p.get("dimensions") is not None:
            order = ints(p["dimensions"])
            kind = {"shape": [int(avals[0].shape[d]) for d in order], "dtype": np.dtype(avals[0].dtype).name}
            return [self.emit("reshape", [self.emit("transpose", inputs, kind, order=order)], eqn.outvars[0].aval)]
        return one("reshape")

    def do_squeeze(self, eqn, p, inputs, avals, one):
        return one("reshape")

    do_expand_dims = do_squeeze

    def do_transpose(self, eqn, p, inputs, avals, one):
        return one("transpose", order=ints(p["permutation"]))

    def do_concatenate(self, eqn, p, inputs, avals, one):
        return one("concatenate", axis=int(p["dimension"]))

    def do_stack(self, eqn, p, inputs, avals, one):
        axis, out = int(p["axis"]) % eqn.outvars[0].aval.ndim, eqn.outvars[0].aval
        row = {"shape": [1 if d == axis else int(n) for d, n in enumerate(out.shape)], "dtype": np.dtype(out.dtype).name}
        others = [d for d in range(out.ndim) if d != axis]
        rows = [self.emit("broadcast", [x], row, axes=others) for x in inputs]
        return [self.emit("concatenate", rows, out, axis=axis)]

    def do_unstack(self, eqn, p, inputs, avals, one):
        axis, results = int(p["axis"]) % avals[0].ndim, []
        for i, v in enumerate(eqn.outvars):
            start, end = [0] * avals[0].ndim, ints(avals[0].shape)
            start[axis], end[axis] = i, i + 1
            row = {"shape": [1 if d == axis else n for d, n in enumerate(end)], "dtype": np.dtype(avals[0].dtype).name}
            results.append(self.emit("reshape", [self.emit("slice", inputs, row, start=start, end=end)], v.aval))
        return results

    def do_split(self, eqn, p, inputs, avals, one):
        axis, at, parts = int(p["axis"]), 0, []
        for v in eqn.outvars:
            start, end = [0] * v.aval.ndim, ints(avals[0].shape)
            start[axis], end[axis] = at, at + v.aval.shape[axis]
            at = end[axis]
            parts.append(self.emit("slice", inputs, v.aval, start=start, end=end))
        return parts

    def do_slice(self, eqn, p, inputs, avals, one):
        strides = p["strides"]
        if strides is None or all(s == 1 for s in strides):
            return one("slice", start=ints(p["start_indices"]), end=ints(p["limit_indices"]))

        def steps(x):
            for axis, (start, end, step) in enumerate(zip(p["start_indices"], p["limit_indices"], strides)):
                x = jnp.take(x, jnp.asarray(np.arange(start, end, step), jnp.int32), axis=axis, mode="clip")
            return x

        return self.replace(steps, avals, inputs)

    def do_empty(self, eqn, p, inputs, avals, one):
        out = eqn.outvars[0].aval
        # Whatever was in memory. Often nobody uses it, so a type that the browser does not have is no problem.
        dtype = np.dtype(out.dtype).name if np.dtype(out.dtype).name in DTYPES else "int32"
        return [self.emit("broadcast", [literal(np.zeros((), dtype))], {"shape": ints(out.shape), "dtype": dtype}, axes=[])]

    def do_rev(self, eqn, p, inputs, avals, one):
        return one("flip", axes=ints(p["dimensions"]))

    def do_pad(self, eqn, p, inputs, avals, one):
        config = [ints(c) for c in p["padding_config"]]
        if all(inside == 0 and low >= 0 and high >= 0 for low, high, inside in config):
            return one("pad", width=[[low, high] for low, high, _ in config])
        positions = []
        for size, n, (low, _, inside) in zip(avals[0].shape, eqn.outvars[0].aval.shape, config):
            at = (np.arange(n) - low) / (inside + 1)
            positions.append(np.where((at == np.floor(at)) & (at >= 0) & (at < size), at, size).astype(np.int32))

        def spread(x, filler):
            for axis, at in enumerate(positions):
                size = x.shape[axis]
                taken = jnp.take(x, jnp.asarray(np.minimum(at, max(size - 1, 0))), axis=axis, mode="clip")
                shape = [1] * x.ndim
                shape[axis] = -1
                x = jnp.where(jnp.asarray(at < size).reshape(shape), taken, filler)
            return x

        return self.replace(spread, avals, inputs)

    def do_iota(self, eqn, p, inputs, avals, one):
        return one("iota", axis=int(p["dimension"]))

    # Numbers

    def do_convert_element_type(self, eqn, p, inputs, avals, one):
        if self.kind(inputs[0]) == np.dtype(eqn.outvars[0].aval.dtype).name and isinstance(inputs[0], int):
            return inputs
        return one("convert")

    def do_bitcast_convert_type(self, eqn, p, inputs, avals, one):
        return one("bitcast")

    def do_reduce_precision(self, eqn, p, inputs, avals, one):
        if p["exponent_bits"] >= 8 and p["mantissa_bits"] >= 23:
            return inputs
        raise Unsupported("reduce_precision")

    def do_select_n(self, eqn, p, inputs, avals, one):
        which, *cases = inputs
        if avals[0].dtype == bool:
            return [self.emit("where", [which, cases[1], cases[0]], eqn.outvars[0].aval)]
        flags = {"shape": ints(avals[0].shape), "dtype": "bool"}
        result = cases[-1]
        for number in reversed(range(len(cases) - 1)):
            is_it = self.emit("le", [which, literal(np.asarray(number, avals[0].dtype))], flags)
            result = self.emit("where", [is_it, cases[number], result], eqn.outvars[0].aval)
        return [result]

    def do_argmax(self, eqn, p, inputs, avals, one):
        return one(eqn.primitive.name, axis=int(p["axes"][0]))

    do_argmin = do_argmax

    def do_dot_general(self, eqn, p, inputs, avals, one):
        (left, right), (left_batch, right_batch) = p["dimension_numbers"]
        sides = {"left": ints(left), "right": ints(right), "leftBatch": ints(left_batch), "rightBatch": ints(right_batch)}
        return one("dot", **sides)

    def do_conv_general_dilated(self, eqn, p, inputs, avals, one):
        d, groups, batches = p["dimension_numbers"], p["feature_group_count"], p["batch_group_count"]
        padding = [tuple(ints(x)) for x in p["padding"]]
        spread = ints(p["lhs_dilation"])
        out = eqn.outvars[0].aval

        def arrange(x, kernel):
            """Examples, channels, places. Negative padding and groups of examples do not exist in the browser."""
            x, kernel = x.transpose(d.lhs_spec), kernel.transpose(d.rhs_spec)
            if min(min(pair) for pair in padding) < 0:
                x = lax.pad(x, jnp.zeros((), x.dtype), [(0, 0, 0)] * 2 + [(low, high, n - 1) for (low, high), n in zip(padding, spread)])
            if batches > 1:
                x = x.reshape(batches, -1, *x.shape[1:]).swapaxes(0, 1)
                x = x.reshape(x.shape[0], -1, *x.shape[3:])
            return x, kernel

        avals = [a for a in avals]
        x, kernel = self.replace(arrange, avals, inputs)
        if min(min(pair) for pair in padding) < 0:
            padding, spread = [(0, 0)] * len(padding), [1] * len(padding)
        plain = {"shape": [int(out.shape[axis]) for axis in d.out_spec], "dtype": np.dtype(out.dtype).name}
        params = {"strides": ints(p["window_strides"]), "padding": [list(pair) for pair in padding], "spread": spread}
        params |= {"kernelSpread": ints(p["rhs_dilation"]), "groups": int(groups * batches)}
        result = self.emit("conv", [x, kernel], plain, **params)
        return [self.emit("transpose", [result], out, order=[int(i) for i in np.argsort(d.out_spec)])]

    def do_sort(self, eqn, p, inputs, avals, one):
        axis, keys = int(p["dimension"]), p["num_keys"]
        if keys != 1:
            raise Unsupported("sorting by several keys")
        if len(inputs) == 1:
            return one("sort", axis=axis)
        order = self.emit("argsort", [inputs[0]], {"shape": ints(avals[0].shape), "dtype": "int32"}, axis=axis)
        along = jax.ShapeDtypeStruct(avals[0].shape, jnp.int32)
        take = lambda x, at: jnp.take_along_axis(x, at, axis=axis, mode="clip")
        return [self.replace(take, [a, along], [x, order])[0] for x, a in zip(inputs, avals)]

    def do_top_k(self, eqn, p, inputs, avals, one):
        k = int(p["k"])

        def best(x):
            order = jnp.argsort(-x, axis=-1, stable=True)[..., :k]
            return jnp.take_along_axis(x, order, axis=-1, mode="clip"), order.astype(eqn.outvars[1].aval.dtype)

        return self.replace(best, avals, inputs)

    # Reading and writing at computed places. Everything happens on the flat tensor: one number says where.

    def do_gather(self, eqn, p, inputs, avals, one):
        numbers, mode = p["dimension_numbers"], p["mode"]
        if p.get("slice_sizes") is None:
            raise Unsupported("gather without sizes")
        rows = simple_rows(avals[0].shape, avals[1].shape, numbers, p["slice_sizes"])
        safe = mode == lax.GatherScatterMode.PROMISE_IN_BOUNDS or mode == lax.GatherScatterMode.CLIP
        if rows is not None and safe:
            size = avals[0].shape[rows]
            clip = lambda at: jnp.clip(at.reshape(at.shape[:-1]), 0, size - 1).astype(jnp.int32)
            at = self.replace(clip, [avals[1]], [inputs[1]])[0]
            return [self.emit("take", [inputs[0], at], eqn.outvars[0].aval, axis=rows)]

        out = eqn.outvars[0].aval
        fill = p.get("fill_value")
        if fill is None:
            fill = np.nan if jnp.issubdtype(out.dtype, jnp.inexact) else _extreme(out.dtype, True) if out.dtype == jnp.int32 else 0

        def positions(at):
            return places(
                avals[0].shape, out.shape, at, numbers.offset_dims, numbers.collapsed_slice_dims, numbers.start_index_map,
                numbers.operand_batching_dims, numbers.start_indices_batching_dims, p["slice_sizes"], mode,
            )  # fmt: skip

        at, inside = self.replace(positions, [avals[1]], [inputs[1]])
        size = math.prod(avals[0].shape)
        flat = self.emit("reshape", [inputs[0]], {"shape": [size], "dtype": np.dtype(avals[0].dtype).name})
        taken = self.emit("take", [flat, at], out, axis=0)
        if safe:
            return [taken]
        return [self.emit("where", [inside, taken, literal(np.asarray(fill, out.dtype))], out)]

    def scatter(self, eqn, p, inputs, avals, add: bool):
        numbers, mode, x = p["dimension_numbers"], p["mode"], avals[0]
        window = [
            1 if d in numbers.inserted_window_dims or d in numbers.operand_batching_dims else None for d in range(x.ndim)
        ]
        sizes = iter(avals[2].shape[d] for d in numbers.update_window_dims)
        window = [next(sizes) if w is None else w for w in window]
        total = math.prod(x.shape)

        def positions(at):
            at, inside = places(
                x.shape, avals[2].shape, at, numbers.update_window_dims, numbers.inserted_window_dims,
                numbers.scatter_dims_to_operand_dims, numbers.operand_batching_dims, numbers.scatter_indices_batching_dims,
                window, mode,
            )  # fmt: skip
            return jnp.where(inside, at, total).reshape(-1)  # one place more, for what falls outside

        at = self.replace(positions, [avals[1]], [inputs[1]])[0]
        dtype = np.dtype(x.dtype).name
        updates = self.emit("reshape", [inputs[2]], {"shape": [math.prod(avals[2].shape)], "dtype": dtype})
        target = {"shape": list(x.shape), "dtype": dtype}

        def spread(what):
            long = self.emit("scatter_add", [what, at], {"shape": [total + 1], "dtype": dtype})
            short = self.emit("slice", [long], {"shape": [total], "dtype": dtype}, start=[0], end=[total])
            return self.emit("reshape", [short], target)

        written = spread(updates)
        if add:
            return [self.emit("add", [inputs[0], written], target)]
        ones = self.emit("broadcast", [literal(np.ones((), x.dtype))], self.types[updates], axes=[])
        touched = self.emit("gt", [spread(ones), literal(np.zeros((), x.dtype))], {**target, "dtype": "bool"})
        return [self.emit("where", [touched, written, inputs[0]], target)]

    def do_scatter_add(self, eqn, p, inputs, avals, one):
        if avals[0].dtype == bool:
            raise Unsupported("adding to true and false")
        return self.scatter(eqn, p, inputs, avals, add=True)

    def do_scatter(self, eqn, p, inputs, avals, one):
        if not p["unique_indices"] and math.prod(avals[1].shape[:-1]) != 1:
            raise Unsupported("writing to several places that could be the same; pass unique_indices=True if they never are")
        if avals[0].dtype == bool:
            raise Unsupported("writing true and false to computed places")
        return self.scatter(eqn, p, inputs, avals, add=False)

    def do_dynamic_slice(self, eqn, p, inputs, avals, one):
        sizes = ints(p["slice_sizes"])

        def take(x, *starts):
            for axis, (start, n) in enumerate(zip(starts, sizes)):
                if n != x.shape[axis]:
                    start = jnp.clip(start.astype(jnp.int32), 0, x.shape[axis] - n)
                    x = jnp.take(x, start + jnp.arange(n), axis=axis, mode="clip")
            return x

        return self.replace(take, avals, inputs)

    def do_dynamic_update_slice(self, eqn, p, inputs, avals, one):
        def write(x, update, *starts):
            inside = jnp.ones((), bool)
            for axis, start in enumerate(starts):
                n, size = update.shape[axis], x.shape[axis]
                if n == size:
                    continue
                at = jnp.arange(size) - jnp.clip(start.astype(jnp.int32), 0, size - n)
                shape = [1] * x.ndim
                shape[axis] = size
                inside = inside & ((at >= 0) & (at < n)).reshape(shape)
                update = jnp.take(update, jnp.clip(at, 0, n - 1), axis=axis, mode="clip")
            return jnp.where(inside, update, x)

        return self.replace(write, avals, inputs)

    # Loops and choices

    def do_cond(self, eqn, p, inputs, avals, one):
        """Both ways are computed, and one is kept."""
        which, *rest = inputs
        ways = [self.call(branch, rest) for branch in p["branches"]]
        results = []
        for number, v in enumerate(eqn.outvars):
            result = ways[-1][number]
            for choice in reversed(range(len(ways) - 1)):
                is_it = self.emit("le", [which, literal(np.asarray(choice, avals[0].dtype))], {"shape": [], "dtype": "bool"})
                flags = self.emit("broadcast", [is_it], {**type_of(v.aval), "dtype": "bool"}, axes=[])
                result = self.emit("where", [flags, ways[choice][number], result], v.aval)
            results.append(result)
        return results

    def do_scan(self, eqn, p, inputs, avals, one):
        length = p["length"]
        groups = lambda values: [list(group) for group in p["ft_in"].update(values).unpack()]
        (fixed, state, sequences), (_, _, kinds) = groups(inputs), groups(avals)
        if length > LONGEST_LOOP:
            raise Unsupported(f"a loop with {length} rounds (at most {LONGEST_LOOP})")
        carried = len(state)
        collected: list[list] = [None] * length
        for i in reversed(range(length)) if p["reverse"] else range(length):
            now = []
            for x, a in zip(sequences, kinds):
                row = {"shape": [1, *ints(a.shape[1:])], "dtype": np.dtype(a.dtype).name}
                part = self.emit("slice", [x], row, start=[i] + [0] * (a.ndim - 1), end=[i + 1, *ints(a.shape[1:])])
                now.append(self.emit("reshape", [part], {**row, "shape": row["shape"][1:]}))
            results = self.call(p["jaxpr"], [*fixed, *state, *now])
            state, collected[i] = results[:carried], results[carried:]
        stacked = []
        for number, v in enumerate(eqn.outvars[carried:]):
            whole = type_of(v.aval)
            row = {**whole, "shape": [1, *whole["shape"][1:]]}
            rows = [self.emit("broadcast", [c[number]], row, axes=list(range(1, len(whole["shape"])))) for c in collected]
            stacked.append(self.emit("concatenate", rows, whole, axis=0))
        return [*state, *stacked]

    def do_while(self, eqn, p, inputs, avals, one):
        raise Unsupported("a loop whose length is only known while it runs (use lax.scan, or fori_loop with fixed limits)")

    def kind(self, name) -> str:
        return self.types[name]["dtype"] if isinstance(name, int) else name["dtype"]


def simple_rows(shape, at_shape, numbers, sizes) -> int | None:
    """The axis, if this only takes whole rows along one axis, as embeddings do."""
    if len(numbers.start_index_map) != 1 or numbers.operand_batching_dims:
        return None
    axis = numbers.start_index_map[0]
    full = all(n == (1 if d == axis else shape[d]) for d, n in enumerate(sizes))
    index_rank = len(at_shape) - 1
    offsets = (*range(axis), *range(axis + index_rank, index_rank + len(shape) - 1))
    return axis if full and tuple(numbers.collapsed_slice_dims) == (axis,) and tuple(numbers.offset_dims) == offsets else None


def places(shape, out_shape, at, offset_dims, collapsed, index_map, batch, at_batch, sizes, mode):
    """Where each number of the result lies in the flat tensor, and whether its slice is inside. As defined by XLA."""
    strides = [math.prod(shape[d + 1 :]) for d in range(len(shape))]
    at = at.astype(jnp.int32)
    outer = [d for d in range(len(out_shape)) if d not in offset_dims]  # these run over the rows of `at`
    flat = jnp.zeros(at.shape[:-1], jnp.int32)
    inside = jnp.ones(at.shape[:-1], bool)
    for column, d in enumerate(index_map):
        start, last = at[..., column], shape[d] - sizes[d]
        inside = inside & (start >= 0) & (start <= last)
        flat = flat + jnp.clip(start, 0, max(last, 0)) * strides[d]
    for d, a in zip(batch, at_batch):
        line = [1] * (at.ndim - 1)
        line[a] = -1
        flat = flat + jnp.arange(shape[d]).reshape(line) * strides[d]
    wide = [out_shape[d] if d in outer else 1 for d in range(len(out_shape))]
    flat, inside = flat.reshape(wide), inside.reshape(wide)
    for d, o in zip([d for d in range(len(shape)) if d not in collapsed and d not in batch], offset_dims):
        line = [1] * len(out_shape)
        line[o] = -1
        flat = flat + jnp.arange(out_shape[o]).reshape(line) * strides[d]
    if mode == lax.GatherScatterMode.CLIP or mode == lax.GatherScatterMode.PROMISE_IN_BOUNDS:
        inside = jnp.ones_like(inside)
    return jnp.broadcast_to(flat, out_shape), jnp.broadcast_to(inside, out_shape)


def ints(values) -> list[int]:
    return [int(v) for v in values]


def literal(value, dtype=None) -> dict:
    """A single number inside of an operation. JSON has no infinity."""
    value = np.asarray(value, dtype)
    kind = type_of(value)["dtype"]
    number = value.item()
    if isinstance(number, float) and not math.isfinite(number):
        number = str(number)
    return {"value": number, "dtype": kind}


def where(eqn) -> str:
    from jax._src import source_info_util

    try:
        return source_info_util.summarize(eqn.source_info)
    except Exception:
        return str(eqn.primitive)
