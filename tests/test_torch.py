"""PyTorch models: loss and gradients as from PyTorch itself, and training as with its own optimizer."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import optax  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from borrowgpu import record  # noqa: E402
from test_same_as_jax import run_cases  # noqa: E402
from torch import nn  # noqa: E402

torch.manual_seed(0)
images, kinds = torch.randn(64, 1, 10, 10), None
kinds = (images.mean((1, 2, 3)) * 20).long().clamp(-2, 2) + 2
tokens = torch.randint(0, 40, (3, 16))
over_all = lambda y, t: F.cross_entropy(y.reshape(-1, y.shape[-1]), t.reshape(-1))


class Gpt(nn.Module):
    def __init__(self, width=32, heads=4):
        super().__init__()
        self.tokens, self.places, self.heads = nn.Embedding(40, width, padding_idx=0), nn.Embedding(16, width), heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out, self.head = nn.Linear(width, 3 * width), nn.Linear(width, width), nn.Linear(width, 40, bias=False)
        self.wide = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, t):
        batch, length = t.shape
        x = self.tokens(t) + self.places(torch.arange(length, device=t.device))
        q, k, v = (a.view(batch, length, self.heads, -1).transpose(1, 2) for a in self.qkv(self.norm1(x)).chunk(3, -1))
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(batch, length, -1))
        return self.head(x + self.wide(self.norm2(x)))


class Lstm(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn, self.out = nn.LSTM(10, 12, batch_first=True), nn.Linear(12, 5)

    def forward(self, x):
        return self.out(self.rnn(x[:, 0])[0][:, -1])


def network(*middle):
    """Without a bias before a normalization: it has no effect, and Adam makes its rounding errors large."""
    return nn.Sequential(nn.Conv2d(1, 8, 3, bias=not middle), *middle, nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 5))


few = images[:4], kinds[:4], F.cross_entropy
MODELS = {
    "network": (network(), *few),
    "batch norm, eval": (network(nn.BatchNorm2d(8)).eval(), *few),
    "groups": (network(nn.GroupNorm(4, 8), nn.Conv2d(8, 8, 3, padding=1, groups=8)), *few),
    "gpt": (Gpt(), tokens, tokens.roll(-1, 1), over_all),
    "lstm": (Lstm(), *few),
    "autoencoder": (nn.Sequential(nn.Conv2d(1, 8, 4, 2, 1), nn.Tanh(), nn.ConvTranspose2d(8, 1, 4, 2, 1), nn.Sigmoid()), images[:4], images[:4].abs().clamp(0, 1), F.mse_loss),
}
TRAINED = {"network": network(), "batch norm": network(nn.BatchNorm2d(8)), "batch norm, plain average": network(nn.BatchNorm2d(8, momentum=None))}
STEPS = 30


def train_with_torch(model):
    model = copy.deepcopy(model)
    optimizer, losses = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01), []
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(images), kinds)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses, {k: v.numpy() for k, v in model.state_dict().items()}


# Before torchax is loaded: after that, the optimizers of PyTorch do not work any more
EXPECTED = {name: train_with_torch(model) for name, model in TRAINED.items()}
pytest.importorskip("torchax", exc_type=Exception)
from borrowgpu.torch import State, from_torch, function, load, training  # noqa: E402

small = lambda t: np.asarray(jnp.asarray(t.numpy()))


@pytest.fixture(scope="module")
def answers(tmp_path_factory):
    cases = {}
    for name, (model, x, y, loss) in MODELS.items():
        weights, buffers, call = from_torch(model)
        f = lambda w, b, x, y, call=call, loss=function(loss): jax.value_and_grad(lambda w: loss(call(w, b, x)[0], y))(w)
        cases[name] = f, (weights, buffers, small(x), small(y)), 1
    for name, model in TRAINED.items():
        state, _ = training(model, F.cross_entropy, optax.adamw(3e-3, weight_decay=0.01), batch=64)
        _, _, call = from_torch(model)
        loss, optimizer = function(F.cross_entropy), optax.adamw(3e-3, weight_decay=0.01)

        def step(state, x, y, call=call):  # all examples in their order, as above
            def wrong(w):
                out, buffers = call(w, state.buffers, x)
                return loss(out, y), buffers

            (value, buffers), slopes = jax.value_and_grad(wrong, has_aux=True)(state.weights)
            updates, rest = optimizer.update(slopes, state.optimizer, state.weights)
            return State(optax.apply_updates(state.weights, updates), buffers, rest), value

        cases[f"training, {name}"] = step, (state, small(images), small(kinds)), STEPS
    return run_cases(cases, tmp_path_factory.mktemp("torch"))


@pytest.mark.parametrize("name", MODELS)
def test_gradients(name, answers):
    model, x, y, loss = MODELS[name]
    value = loss(model(x), y)
    right = dict(zip((n for n, _ in model.named_parameters()), torch.autograd.grad(value, list(model.parameters()))))
    _, (got, *slopes) = answers[name]
    np.testing.assert_allclose(got, value.item(), rtol=1e-5)
    largest = max(g.abs().max().item() for g in right.values())
    for key, slope in zip(sorted(right), slopes, strict=True):
        np.testing.assert_allclose(slope, right[key], atol=2e-5 * largest, err_msg=key)


@pytest.mark.parametrize("name", TRAINED)
def test_training(name, answers):
    losses, weights = EXPECTED[name]
    _, results = answers[f"training, {name}"]
    np.testing.assert_allclose(results[:STEPS], losses, atol=1e-4)
    state, _ = training(TRAINED[name], F.cross_entropy, optax.adamw(3e-3, weight_decay=0.01), batch=64)
    state = jax.tree.unflatten(jax.tree.structure(state), results[STEPS:])
    model = copy.deepcopy(TRAINED[name])
    load(model, state)
    for key, value in model.state_dict().items():
        np.testing.assert_allclose(value, weights[key], atol=2e-3, err_msg=key)


def test_step_with_dropout_can_be_recorded():
    model = network(nn.Dropout(0.3), nn.BatchNorm2d(8))
    state, step = training(model, F.cross_entropy, optax.adamw(1e-3), batch=8)
    program = record(step, state, np.int32(0), small(images), small(kinds))
    before = [(tuple(x.shape), x.dtype.name) for x in jax.tree.leaves(state)]
    assert [(tuple(t["shape"]), t["dtype"]) for t in program.out_types[: len(before)]] == before
    (_, report) = step(state, 0, small(images), small(kinds))
    assert np.isfinite(report["loss"])
