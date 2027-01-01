"""PyTorch models. torchax by Google turns them into functions of JAX, and from there everything works as always.

    state, step = borrowgpu.torch.training(model, F.cross_entropy, optax.adamw(1e-3), batch=64)
    state, report = gpu.loop(step, state, 1000, inputs, targets)
    borrowgpu.torch.load(model, gpu.get(state))

The model and the loss are PyTorch, the optimizer is from Optax. While torchax is loaded, the optimizers of PyTorch itself
do not work in the same program.
"""

from __future__ import annotations

import contextlib
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class State(NamedTuple):
    weights: dict
    buffers: dict  # what a model remembers besides its weights, such as the averages of batch normalization
    optimizer: Any


def _torchax():
    try:
        import torchax
        from torchax import interop
    except (ImportError, AttributeError) as error:  # AttributeError: an older torchax with a newer PyTorch
        raise ImportError("PyTorch models need torchax: pip install git+https://github.com/google/torchax") from error
    return torchax, interop


def function(f: Callable) -> Callable:
    """A function of PyTorch, such as `F.cross_entropy`, as one for JAX."""
    f = _torchax()[1].jax_view(f)
    return lambda *args: f(*jax.tree.map(jnp.asarray, args))


@contextlib.contextmanager
def _with_averages(model):
    """torchax calculates batch normalization, but does not keep the averages that the model needs later, in `eval()`."""
    from torch.nn.modules.batchnorm import _BatchNorm

    def remember(norm, inputs):
        if not norm.training or norm.running_mean is None:
            return
        x = inputs[0].detach()
        axes = [d for d in range(x.ndim) if d != 1]
        share = 1.0 / (norm.num_batches_tracked + 1) if norm in plain else norm.momentum
        norm.running_mean.copy_(norm.running_mean * (1 - share) + x.mean(axes) * share)
        norm.running_var.copy_(norm.running_var * (1 - share) + x.var(axes, unbiased=True) * share)

    norms = [m for m in model.modules() if isinstance(m, _BatchNorm)]
    hooks = [m.register_forward_pre_hook(remember) for m in norms]
    plain = {m for m in norms if m.momentum is None}  # an average over everything; PyTorch counts in a way that cannot be recorded
    for norm in plain:
        norm.momentum = 0.0
    try:
        yield
    finally:
        for norm in plain:
            norm.momentum = None
        for hook in hooks:
            hook.remove()


def from_torch(model) -> tuple[dict, dict, Callable]:
    """The weights and buffers of a model, and the model as a function for JAX:

    `output, buffers = call(weights, buffers, *inputs, key=key)`

    The model stays in the mode it is in, `train()` or `eval()`. `key` is for dropout.
    """
    import torch

    torchax, interop = _torchax()
    array = lambda tensor: np.array(jnp.asarray(tensor.detach().cpu().numpy()))  # 64 bits become 32
    weights = {name: array(p) for name, p in model.named_parameters()}
    buffers = {name: array(b) for name, b in model.named_buffers()}

    def call(weights, buffers, *inputs, key=None):
        weights, buffers, inputs = jax.tree.map(jnp.asarray, (weights, buffers, inputs))

        def forward(weights, buffers, inputs):
            buffers = dict(buffers)  # the model writes new ones into it
            with _with_averages(model):
                return torch.func.functional_call(model, {**weights, **buffers}, inputs), buffers

        if key is None:
            return interop.jax_view(forward)(weights, buffers, inputs)
        with torchax.default_env().override_property(prng=key):
            return interop.jax_view(forward)(weights, buffers, inputs)

    return weights, buffers, call


def training(model, loss: Callable, optimizer, batch: int, seed: int = 0) -> tuple[State, Callable]:
    """The state to begin with, and a step for `gpu.loop(step, state, steps, inputs, targets)`.

    Each step takes `batch` random examples of the data, which is in the tab as well. `loss(outputs, targets)` is a
    function of PyTorch, `optimizer` one of Optax.
    """
    weights, buffers, call = from_torch(model)
    loss = function(loss)

    def step(state: State, number, inputs, targets):
        choose, drop = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), number))
        at = jax.random.randint(choose, (batch,), 0, inputs.shape[0])
        x, y = inputs[at], targets[at]

        def wrong(weights):
            outputs, buffers = call(weights, state.buffers, x, key=drop)
            return loss(outputs, y), {name: b.astype(state.buffers[name].dtype) for name, b in buffers.items()}

        (value, buffers), slopes = jax.value_and_grad(wrong, has_aux=True)(state.weights)
        updates, rest = optimizer.update(slopes, state.optimizer, state.weights)
        weights = jax.tree.map(lambda w, u: w + u.astype(w.dtype), state.weights, updates)
        return State(weights, buffers, rest), {"loss": value}

    return State(weights, buffers, optimizer.init(weights)), step


def load(model, state: State) -> None:
    """Puts trained weights back into the model. They have to be on this computer: `load(model, gpu.get(state))`."""
    import torch

    own = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    with torch.no_grad():
        for name, value in {**state.weights, **state.buffers}.items():
            own[name].data = torch.from_numpy(np.array(value)).to(own[name].dtype)
