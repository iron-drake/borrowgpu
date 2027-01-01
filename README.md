# JaxTab

Run JAX on another computer's GPU through a browser tab. Powered by WebGPU, nothing to install there.

```python
import jaxtab

gpu = jaxtab.connect("K7FP-29QX-MR4T-8BWC")              # the code that the tab shows
state, report = gpu.loop(train_step, state, 1000, data)  # your JAX function; the whole loop runs in the tab
params = gpu.get(state[0])
```

Your function is ordinary JAX. Gradients, Optax and your own model stay as they are. JAX records the function on your
computer, which needs no GPU, and the tab gets a list of operations on tensors. No code arrives there. The two computers
talk directly with WebRTC if their networks allow it.

JaxTab is not connected with Google or the JAX team. The tab computes with [jax-js](https://github.com/ekzhang/jax-js) by
Eric Zhang.

## How to use it

1. On the computer with Python (3.12 or later; JAX for the CPU is enough):

       pip install https://github.com/iron-drake/jaxtab/releases/download/v0.1.0/jaxtab-0.1.0-py3-none-any.whl

2. On the computer with the GPU, open **https://iron-drake.github.io/jaxtab/** in a current browser. The page
   shows a code. Edge was faster than Firefox, and Chrome should be the same as Edge.
3. Call `jaxtab.connect` with the code, and click "Allow" on the page.

The code works once and expires after 10 minutes. The connection has no time limit: it stays open until you click "End the
connection" or close the tab. Until then, the same computer can come back without a new code.

This is a first version. Its names and its format can still change.

| | |
|---|---|
| `gpu.loop(step, state, steps, *rest)` | Repeats `state, report = step(state, number, *rest)` in the tab. `report` is a dictionary of single numbers, such as the loss. The page draws them. |
| `gpu.run(function, *args)` | Computes a function once. |
| `gpu.put(tree)`, `gpu.get(tree)` | Copies tensors there and back. Results stay there until you get them. |
| `jaxtab.connect()` | Without a code: the last connection again, for the next program. |

`step` gets the number of the step, so it can take its batch from data that is already in the tab. See
[examples/train.py](examples/train.py). Save your state from time to time: if the tab is closed, everything in it is gone.

Two more examples: [digits.py](examples/digits.py) learns to read handwriting with convolutions and dropout, and
[galaxy.py](examples/galaxy.py) lets two galaxies collide, without any learning.

**For agents:** this is all there is, use it from Python. Ask your user to open the page and to send you the code. Long
loops should run in parts of some hundred steps.

## Is it safe?

For the computer with the GPU: the page can only do the arithmetic listed in `src/program.ts`. Like any web page, it
cannot reach files, programs or other tabs. It uses 3 GB of GPU memory at most, and "End the connection" stops everything.
It can make the computer slow and warm.

For your data: what is sent is encrypted from Python to the tab, with a secret that is part of the code. The relay cannot
read it, and normally only introduces the two sides. But who hands out the page could hand out another one. So use a page
that you trust. The one on GitHub Pages is built from this repository by GitHub itself.

## A relay of your own

A small relay introduces the two sides, which takes a few kilobytes. Normally that is one at irondrake.dev. It sees
when and from which addresses the two sides connect, and how much they send if it goes through there, but not what.
If there is no direct way between two networks, it passes on up to 50 MB per connection.

To need nobody else, run `jaxtab relay --tunnel` on the computer with Python. It hands out the page as well, prints its
address, and has no limit. `jaxtab.connect` finds it by itself. It needs
[cloudflared](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/downloads/), because
browsers only give their GPU to pages with https. If the tab is on the same computer, leave out `--tunnel`.

For a copy of the page on GitHub Pages or another plain web server: `npm run build && node site.ts https://your.relay/`
writes it into the folder `site`, and the relay has to know it: `jaxtab relay --page https://name.github.io`.

## What works

Most of what models need: matrices, convolutions, pooling, embeddings, normalization, random numbers and dropout,
`scan`, `cond`, `vmap`, `checkpoint`, 16 bit floats, and 16 optimizers of Optax. If something is missing, `record` says so
with the line of your code, before anything runs.

Not yet: bfloat16, uint8, 64 bits and complex numbers; `while_loop`, and loops with more than 1,024 rounds inside of a
step; Cholesky, SVD, `lgamma`.

Differences: WebGPU allows an error of 2^-11 in the sine and cosine. NaN in a maximum or minimum is not tested.

## How fast is it?

A Mac with an M3, controlled from a server with 4 cores and no GPU, 1 January 2027. In Edge 159, directly connected:

| | |
|---|---|
| A message there and back | 8 ms |
| 16 MB there / back | 0.9 / 1.1 s |
| Matrices of 512 / 1,024 / 2,048 | 616 / 1,133 / 1,155 GFLOP/s |
| GPT with 1.8 million parameters, 32 x 128 letters per step | 0.10 s per step; the server needs 2.4 s |
| Handwritten digits, 1,500 steps with 128 pictures | 61 s, then 98.9% of 10,000 new digits right |
| Two galaxies with 8,192 stars, 1,000 steps | 65 s; the server needs 2.1 s per step, 33 times as long |

In Firefox 162, through the relay, before the encryption: 347 / 879 / 493 GFLOP/s, and 0.13 s per step for the GPT. A GPT
with 10.7 million parameters, 16 x 256 letters and 16 bits took 0.7 s per step and 1.25 GB. After a minute of work, the
Mac got warm there, and everything took two to three times as long.

If something is slow: results that are used in two places are stored. Large ones, such as all distances between many
stars, can be faster if they are calculated twice. See `nearness` in [galaxy.py](examples/galaxy.py).

## Working on it

    python3 -m venv .venv && .venv/bin/pip install -e . optax pytest && npm install && npm run build
    .venv/bin/pytest                                            # the operations against JAX, with WebAssembly in Node
    JAXTAB_DEVICE=browser .venv/bin/pytest tests/test_same_as_jax.py   # the same with WebGPU in Chromium
    JAXTAB_TAB=1 .venv/bin/pytest tests/test_tab.py             # the whole way, in Chromium (or JAXTAB_TAB=firefox)

The tests in browsers need Docker, and imitate a GPU. `MEMORY=900` changes their limit in MB.

1. `python/jaxtab/recorder.py` turns what JAX records into a short list of simple operations.
2. `client.py` sends it, `secure.py` encrypts, `direct.py` is the direct line, `relay.py` introduces the two.
3. `web/` is the page, `src/session.ts` and `src/program.ts` run the list with jax-js.
4. `build.ts` changes three places of jax-js while bundling, so that a step needs memory only for what it still uses.

MIT license.
