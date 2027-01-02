# BorrowGPU

Use another computer's GPU through a browser tab, for JAX and PyTorch. Powered by WebGPU, nothing to install there.

```python
import borrowgpu

gpu = borrowgpu.connect("K7FP-29QX-MR4T-8BWC")           # the code that the tab shows
state, report = gpu.loop(train_step, state, 1000, data)  # your JAX function; the whole loop runs in the tab
params = gpu.get(state[0])
```

Your function is ordinary JAX, or a [PyTorch model](#pytorch). Gradients, Optax and your own model stay as they are. JAX
records the function on your computer, which needs no GPU, and the tab gets a list of operations on tensors. No code
arrives there. The two computers talk directly with WebRTC if their networks allow it.

BorrowGPU is not connected with Google, or the teams of JAX and PyTorch. The tab computes with [jax-js](https://github.com/ekzhang/jax-js) by
Eric Zhang.

## How to use it

1. On the computer with Python (3.12 or later; JAX for the CPU is enough):

       pip install https://github.com/iron-drake/borrowgpu/releases/download/v0.3.0/borrowgpu-0.3.0-py3-none-any.whl

2. On the computer with the GPU, open **https://iron-drake.github.io/borrowgpu/** in a current browser. The page
   shows a code. Edge was faster than Firefox, and Chrome should be the same as Edge.
3. Call `borrowgpu.connect` with the code, and click "Allow" on the page.

The code works once and expires after 10 minutes. The connection has no time limit: it stays open until you click "End the
connection" or close the tab. Until then, the same computer can come back without a new code.

This is a first version. Its names and its format can still change.

| | |
|---|---|
| `gpu.loop(step, state, steps, *rest)` | Repeats `state, report = step(state, number, *rest)` in the tab. `report` is a dictionary of single numbers, such as the loss. The page draws them. |
| `gpu.run(function, *args)` | Computes a function once. |
| `gpu.put(tree)`, `gpu.get(tree)` | Copies tensors there and back. Results stay there until you get them. |
| `borrowgpu.connect()` | Without a code: the last connection again, for the next program. |

`step` gets the number of the step, so it can take its batch from data that is already in the tab. See
[examples/train.py](examples/train.py). Save your state from time to time: if the tab is closed, everything in it is gone.

Two more examples: [digits.py](examples/digits.py) learns to read handwriting with convolutions and dropout, and
[galaxy.py](examples/galaxy.py) lets two galaxies collide, without any learning.

**For agents:** this is all there is, use it from Python. Ask your user to open the page and to send you the code. Long
loops should run in parts of some hundred steps.

## PyTorch

The model and the loss stay PyTorch. [torchax](https://github.com/google/torchax) by Google turns them into JAX, and the
optimizer comes from [Optax](https://optax.readthedocs.io):

```python
import borrowgpu, optax
import torch.nn.functional as F
from borrowgpu.torch import load, training

gpu = borrowgpu.connect("K7FP-29QX-MR4T-8BWC")
state, step = training(model, F.cross_entropy, optax.adamw(1e-3), batch=64)
state, report = gpu.loop(step, state, 1000, inputs, targets)  # each step takes 64 random examples
load(model, gpu.get(state))                                   # the trained weights, back in your model
```

It needs two more packages: `pip install torch` and `pip install git+https://github.com/google/torchax`. The released
version of torchax does not work with PyTorch 2.16. [digits_torch.py](examples/digits_torch.py) is a whole example.

For more than that, `from_torch(model)` gives the weights and the model as a function for JAX, and `function(f)` turns a
function of PyTorch into one.

- Loss and gradients are the same as from PyTorch itself. That was tested with convolutions, groups, LSTM and attention,
  and with small versions of GPT-2, Llama, Qwen3, BERT, ViT and ResNet from Hugging Face. 30 steps of training give the
  same weights as the AdamW of PyTorch.
- Dropout works, with other random numbers than in PyTorch.
- While torchax is loaded, the optimizers of PyTorch itself do not work in the same program.

## Is it safe?

For the computer with the GPU: the page can only do the arithmetic listed in `src/program.ts`. Like any web page, it
cannot reach files, programs or other tabs. It uses 3 GB of GPU memory at most, and "End the connection" stops everything.
It can make the computer slow and warm.

For your data: the computer that lends its GPU has your weights and training data in its memory, and somebody with enough
skill could read them there. So only use one whose owner you trust with them.

On the way, everything is encrypted from Python to the tab, with a secret that is part of the code. The relay cannot read
it, and normally only introduces the two sides. But who hands out the page could hand out another one. So use a page that
you trust. The one on GitHub Pages is built from this repository by GitHub itself.

## The relay, and one of your own

A small relay introduces the two sides, which takes a few kilobytes. Normally that is one at borrowgpu.irondrake.dev, a
[Cloudflare Worker](worker/index.ts). It sees when and from which addresses the two sides connect, stores no addresses,
and does not pass on any data.

So the two networks have to allow a direct connection. Two home networks normally do, mobile networks and strict company
networks often do not. Then run `borrowgpu relay --tunnel` on the computer with Python. It hands out the page as well,
prints its address, and passes on the data, still encrypted. `borrowgpu.connect` finds it by itself. It needs
[cloudflared](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/downloads/), because
browsers only give their GPU to pages with https. If the tab is on the same computer, leave out `--tunnel`.

For a copy of the page on GitHub Pages or another plain web server: `npm run build && node site.ts https://your.relay/`
writes it into the folder `site`, and the relay has to know it: `borrowgpu relay --page https://name.github.io`.

## What works

Most of what models need: matrices, convolutions, pooling, embeddings, normalization, random numbers and dropout,
`scan`, `cond`, `vmap`, `checkpoint`, 16 bit floats, and 16 optimizers of Optax. If something is missing, `record` says so
with the line of your code, before anything runs.

Not yet: bfloat16, uint8, 64 bits and complex numbers; `while_loop`, and loops with more than 1,024 rounds inside of a
step; Cholesky, SVD, `lgamma`.

Differences: WebGPU allows an error of 2^-11 in the sine and cosine. NaN in a maximum or minimum is not tested.

## How fast is it?

A Mac with an M3, controlled from a server with 4 cores and no GPU, 1 and 2 January 2027. In Edge 159,
directly connected. Both are in the same home network, so over the internet, the first two lines will be slower:

| | |
|---|---|
| A message there and back | 8 ms |
| 16 MB there / back | 0.9 / 1.1 s |
| Matrices of 512 / 1,024 / 2,048 | 616 / 1,133 / 1,155 GFLOP/s |
| GPT with 1.8 million parameters, 32 x 128 letters per step | 0.10 s per step; the server needs 1.8 s with JAX and 2.0 s with PyTorch |
| Handwritten digits, 1,500 steps with 128 pictures | 61 s, then 98.9% of 10,000 new digits right; about 4 times as fast as the server |
| The same digits with a PyTorch model, 1,000 steps with 128 pictures | 57 s, then 98.7% right; about 3.5 times as fast as PyTorch on the server |
| Two galaxies with 8,192 stars, 1,000 steps | 65 s; the server needs 1.2 s per step, 19 times as long |

The server had other work to do, so these are its best times.

In Firefox 162, through the relay, before the encryption: 347 / 879 / 493 GFLOP/s, and 0.13 s per step for the GPT. A GPT
with 10.7 million parameters, 16 x 256 letters and 16 bits took 0.7 s per step and 1.25 GB. After a minute of work, the
Mac got warm there, and everything took two to three times as long.

If something is slow: results that are used in two places are stored. Large ones, such as all distances between many
stars, can be faster if they are calculated twice. See `nearness` in [galaxy.py](examples/galaxy.py).

## Working on it

    python3 -m venv .venv && .venv/bin/pip install -e . optax pytest && npm install && npm run build
    .venv/bin/pytest                                            # the operations against JAX, with WebAssembly in Node
                                                                # and PyTorch models, if torch and torchax are there
    BORROWGPU_DEVICE=browser .venv/bin/pytest tests/test_same_as_jax.py   # the same with WebGPU in Chromium
    BORROWGPU_TAB=1 .venv/bin/pytest tests/test_tab.py             # the whole way, in Chromium (or BORROWGPU_TAB=firefox)

The tests in browsers need Docker, and imitate a GPU. `MEMORY=900` changes their limit in MB.

1. `python/borrowgpu/recorder.py` turns what JAX records into a short list of simple operations.
2. `client.py` sends it, `secure.py` encrypts, `direct.py` is the direct line, `relay.py` introduces the two.
3. `web/` is the page, `src/session.ts` and `src/program.ts` run the list with jax-js.
4. `build.ts` changes three places of jax-js while bundling, so that a step needs memory only for what it still uses.

MIT license.
