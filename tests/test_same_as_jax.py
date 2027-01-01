"""Everything in cases.py, compared with JAX. JAXTAB_DEVICE=browser uses WebGPU in Chromium instead of WebAssembly in Node."""

import os
import subprocess
from pathlib import Path

import jax
import numpy as np
import pytest
from cases import CASES
from jaxtab import record
from jaxtab.wire import pack, unpack

HERE = Path(__file__).parent
RUNNER = {"node": ["node", "tests/run-node.ts"], "browser": ["bash", "tests/browser.sh"]}[os.environ.get("JAXTAB_DEVICE", "node")]

# WGSL allows an absolute error of 2^-11 for the sine and cosine, and GPUs use it.
ROUGH_ON_A_GPU = {"sin", "cos", "tan", "choice"}


@pytest.fixture(scope="session")
def answers(tmp_path_factory):
    folder = Path(os.environ.get("JAXTAB_CASES") or tmp_path_factory.mktemp("cases"))
    recorded = {}
    for number, (name, (function, args, rounds, _)) in enumerate(CASES.items()):
        try:
            program = record(function, *args)
        except Exception as error:  # the test of this case reports it
            recorded[name] = error
            continue
        tensors = [np.asarray(a) for a in jax.tree.leaves(args)] + program.constants
        (folder / f"{number:03}.case").write_bytes(pack({"program": program.header(), "rounds": rounds}, tensors))
        recorded[name] = folder / f"{number:03}.answer"
    parts = 3 if RUNNER[0] == "node" else 1
    running = [subprocess.Popen([*RUNNER, str(folder), *([str(n), str(parts)] if parts > 1 else [])], cwd=HERE.parent) for n in range(parts)]
    assert [p.wait(timeout=900) for p in running] == [0] * parts
    return recorded


@pytest.mark.parametrize("name", CASES)
def test_same(name, answers):
    function, args, rounds, tolerance = CASES[name]
    if name in ROUGH_ON_A_GPU and RUNNER[0] == "bash":
        tolerance = 2**-11
    if isinstance(answers[name], Exception):
        raise answers[name]
    assert answers[name].exists(), "the program ended before it gave an answer"
    header, results = unpack(answers[name].read_bytes())
    if "does not support shader-f16" in header.get("error", ""):
        pytest.skip("this GPU has no 16 bit numbers")
    assert "error" not in header, header["error"]
    step = jax.jit(function)
    losses = []
    for _ in range(rounds - 1):
        state, loss = step(*args)
        losses.append(loss)
        args = (state, *args[1:])
    expected = step(*args)
    if rounds > 1:
        state, loss = expected
        losses.append(loss)
        expected = [*losses, *jax.tree.leaves(state)]
        print("first and last loss:", float(losses[0]), float(losses[-1]), "milliseconds per step:", np.median(header["milliseconds"]))
    expected = [np.asarray(e) for e in jax.tree.leaves(expected)]
    assert len(results) == len(expected)
    for number, (result, right) in enumerate(zip(results, expected)):
        assert result.shape == right.shape and result.dtype == right.dtype, f"result {number}"
        if right.dtype in (np.float32, np.float16):
            np.testing.assert_allclose(result, right, rtol=tolerance, atol=tolerance, err_msg=f"result {number}")
        else:
            np.testing.assert_array_equal(result, right, err_msg=f"result {number}")
