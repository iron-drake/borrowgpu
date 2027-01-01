"""PyTorch models for JaxTab. torchax by Google turns them into functions of JAX, and the rest works as always."""

from __future__ import annotations


def from_torch(model):
    """The weights of a PyTorch model, its buffers, and the model as a function for JAX:

    `output, buffers = call(weights, buffers, *inputs, key=key)`

    `key` is for dropout. The buffers change if the model is in training mode and has, for example, batch normalization.
    """
    import jax.numpy as jnp
    import torch
    import torchax
    from torchax import interop

    array = lambda tensor: jnp.asarray(tensor.detach().cpu().numpy())
    weights = {name: array(p) for name, p in model.named_parameters()}
    buffers = {name: array(b) for name, b in model.named_buffers()}

    def call(weights, buffers, *inputs, key=None):
        env = torchax.default_env()

        def forward(weights, buffers, inputs):
            buffers = dict(buffers)
            output = torch.func.functional_call(model, {**weights, **buffers}, inputs)
            return output, buffers

        if key is None:
            return interop.jax_view(forward)(weights, buffers, inputs)
        with env.override_property(prng=key):
            return interop.jax_view(forward)(weights, buffers, inputs)

    return weights, buffers, call
