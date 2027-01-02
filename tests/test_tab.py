"""From Python over the relay to a real page in Chromium: BORROWGPU_TAB=1 pytest tests/test_tab.py (after npm run build).
BORROWGPU_TAB=firefox does the same in Firefox, BORROWGPU_TAB=public in Chromium with the public relay."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import gpt
import jax
import numpy as np
import pytest
import borrowgpu
import train
from test_worker import start_worker, stop_worker
from borrowgpu import files

pytestmark = pytest.mark.skipif("BORROWGPU_TAB" not in os.environ, reason="needs Docker, and BORROWGPU_TAB=1")
HERE, PORT = Path(__file__).parent, 4330 if os.environ.get("BORROWGPU_TAB") == "firefox" else 4329
PUBLIC = os.environ.get("BORROWGPU_TAB") == "public"  # with the relay for everybody, worker/index.ts
URL = f"http://localhost:{PORT}/" if PUBLIC else f"http://localhost:{PORT}/test/"
SCRIPT = "tests/open-tab-firefox.mjs" if os.environ.get("BORROWGPU_TAB") == "firefox" else "tests/open-tab.mjs"
LIMIT = os.environ.get("MEMORY", "900")


def wait_for(path: Path, seconds=60):
    end = time.time() + seconds
    while not path.exists() or not path.read_text():
        assert time.time() < end, f"{path.name} did not come"
        time.sleep(0.1)
    return path.read_text()


@pytest.fixture(scope="module")
def tab(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tab")
    files.KEY, files.RELAY = folder / "key.json", folder / "borrowgpu" / "relay.json"
    firefox = os.environ.get("BORROWGPU_TAB") == "firefox"
    page_url = URL if firefox else f"http://localhost:{PORT + 10}/"  # Firefox: the page of the relay. Chromium: one from elsewhere
    site = None
    if not firefox:
        subprocess.run(["node", "site.ts", URL, str(folder / "site")], check=True, cwd=HERE.parent)
        site = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT + 10), "-d", str(folder / "site")], stderr=subprocess.DEVNULL)
    worker = None
    if PUBLIC:
        _, worker = start_worker(PORT, folder, PAGES=page_url.rstrip("/"))
    relay = None if PUBLIC else subprocess.Popen([sys.executable, "-m", "borrowgpu", "relay", "--port", str(PORT), "--path", "test", "--page", page_url.rstrip("/")], cwd=HERE.parent, env={**os.environ, "PYTHONPATH": "python", "XDG_CACHE_HOME": str(folder)})
    page = subprocess.Popen(
        ["docker", "run", "--rm", "--init", "--oom-score-adj=1000", f"--memory={LIMIT}m", f"--memory-swap={LIMIT}m", "--ipc=host",
         "--network=host", "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-v", f"{HERE.parent}:/app:ro", "-v", f"{folder}:/tab",
         "-w", "/app", "mcr.microsoft.com/playwright:v1.66.1-noble", "node", SCRIPT, page_url]
    )  # fmt: skip
    yield folder
    page.terminate()
    if relay:
        relay.terminate()
    if worker:
        stop_worker(worker)
    if site:
        site.terminate()


def test_everything(tab):
    code = wait_for(tab / "code")
    with pytest.raises(borrowgpu.TabError, match="no tab has this code"):
        borrowgpu.connect("AAAA-AAAA-AAAA-AAAA", URL)
    with pytest.raises(ValueError, match="16 letters"):
        borrowgpu.connect("AAAA-AAAA", URL)
    with pytest.raises(borrowgpu.TabError, match="the code is wrong"):  # the right room, but not the secret
        borrowgpu.connect(code[:5] + "AAAA-AAAA-AAAA", URL)
    while (new := wait_for(tab / "code")) == code:
        time.sleep(0.1)
    code = new
    gpu = borrowgpu.connect(code, URL if PUBLIC else None, name="The test")  # knows a relay on this computer
    with pytest.raises(borrowgpu.TabError, match="no tab has this code"):
        borrowgpu.connect(code, URL)  # it only works once
    assert gpu.direct, "the data should not go through the relay"
    assert gpu.facts["gpu"] and files.KEY.stat().st_mode & 0o077 == 0

    # Dropout, with a key from outside
    drop = lambda key, x: jax.numpy.where(jax.random.bernoulli(key, 0.5, x.shape), x, 0)
    key, ones = jax.random.key(1), np.ones((4, 8), np.float32)
    np.testing.assert_array_equal(gpu.get(gpu.run(drop, key, ones)), drop(key, ones))

    # There and back, in several pieces
    big = np.random.default_rng(0).normal(size=(2000, 1500)).astype(np.float32)
    there = gpu.put({"a": big, "b": np.arange(5), "c": 2.5, "d": np.array([True, False, True])})
    here = gpu.get(there)
    np.testing.assert_array_equal(here["a"], big)
    assert here["b"].tolist() == [0, 1, 2, 3, 4] and here["c"] == 2.5 and here["d"].tolist() == [True, False, True]
    total = gpu.run(lambda t, x: (t["a"] * x).sum(0), there, 2.0)
    np.testing.assert_allclose(gpu.get(total), (big * 2).sum(0), rtol=1e-4, atol=1e-3)

    # An error there is an error here, and the connection survives it
    with pytest.raises(borrowgpu.TabError, match="GPU memory"):
        gpu.get(gpu.run(lambda x: jax.numpy.outer(x, x), np.ones(40_000, np.float32)))
    with pytest.raises(TypeError, match="same form"):
        gpu.loop(lambda s, n: (s.sum(), {}), np.ones(3, np.float32), 2)

    # Many steps need no more memory than a few
    square = np.eye(512, dtype=np.float32)
    peaks = []
    for steps in (4, 150):
        gpu.loop(lambda s, n, a: (jax.numpy.tanh(s @ a) + s, {"x": s[0, 0]}), square, steps, square)
        peaks.append(gpu.last["peak"])
    assert peaks[1] < peaks[0] + 5e6, peaks

    # Training, and the same again with JAX here
    config, steps = gpt.Config(32, 16, 32, 4, 2), 80
    optimizer = gpt.optimizer(steps, 3e-3)
    line = (np.arange(4096) * 7 % 13 + np.arange(4096) // 5 % 7).astype(np.int32)
    starts = np.random.default_rng(1).integers(0, 4000, (steps, 8)).astype(np.int32)
    loop = train.make_loop(config, optimizer, 8)
    params = gpt.init(jax.random.key(0), config)
    begin, news = (params, optimizer.init(params)), []
    state, report = gpu.loop(loop, begin, steps, line, starts, on_progress=news.append)
    (tab / "look").touch()
    step, mine, losses = jax.jit(loop), begin, []
    for n in range(steps):
        mine, r = step(mine, np.int32(n), line, starts)
        losses.append(float(r["loss"]))
    assert len(report["loss"]) == steps and news[-1]["step"] == steps
    np.testing.assert_allclose(report["loss"], losses, rtol=3e-3)
    assert losses[-1] < losses[0] / 2
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=5e-3), gpu.get(state[0]), jax.device_get(mine[0]))
    print(gpu.last, gpu.facts)

    # Another program continues with the key of this one
    gpu.close()
    if PUBLIC:
        with pytest.raises(borrowgpu.TabError, match="only introduces"):
            borrowgpu.connect(direct=False)
    again = borrowgpu.connect(direct=PUBLIC)  # this time through the relay, if it passes on data
    assert again.direct == PUBLIC and again.get(again.run(lambda x: x + 1, 1.0)) == 2

    # "End the connection" on the page ends everything
    while not (tab / "3-dark.png").exists():
        time.sleep(0.2)
    (tab / "end").touch()
    log = json.loads(wait_for(tab / "log"))
    assert log["shown"] and log["code"] != code, log
    print(log["log"])
    with pytest.raises(borrowgpu.TabError):
        again.put(1.0)
    with pytest.raises(borrowgpu.TabError):
        borrowgpu.connect()
