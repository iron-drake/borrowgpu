"""Two galaxies of stars collide: every star attracts every other one. No learning, just calculating on the GPU of a tab.

python examples/galaxy.py [--code … --url …] [--stars 8192] [--steps 1000]
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np

SOFT = 0.05  # so that two stars that meet do not fly away


def nearness(places):
    """Between all stars, two by two: 1 / distance. Written out, because the result of a sum would be stored, and storing
    the millions of distances takes far longer than calculating them again wherever they are needed."""
    x, y, z = (places[:, axis][None] - places[:, axis][:, None] for axis in range(3))
    return jax.lax.rsqrt(x * x + y * y + z * z + SOFT**2)


def pull(places, masses):
    """The acceleration of each star."""
    along = lambda axis: ((places[:, axis][None] - places[:, axis][:, None]) * nearness(places) ** 3 * masses).sum(1)
    return jnp.stack([along(axis) for axis in range(3)], -1)


def between(places, masses):
    """The energy between all stars."""
    return -0.5 * (masses * (nearness(places) * masses).sum(1)).sum() + 0.5 * (masses**2).sum() / SOFT


def step(state, number, masses, dt):
    """Leapfrog: it keeps the energy well, which shows whether the result can be true."""
    places, speeds, force = state
    speeds = speeds + force * dt / 2
    places = places + speeds * dt
    force = pull(places, masses)
    speeds = speeds + force * dt / 2
    moving = 0.5 * (masses * (speeds**2).sum(-1)).sum()
    return (places, speeds, force), {"energy": moving + between(places, masses)}


def galaxy(rng, stars, center, speed, tilt):
    """A flat disk that turns around a heavy middle."""
    radius, angle = 0.3 + rng.exponential(0.5, stars), rng.uniform(0, 2 * np.pi, stars)
    places = np.stack([radius * np.cos(angle), radius * np.sin(angle), rng.normal(0, 0.03, stars)], -1)
    masses = np.full(stars, 0.2 / stars)
    places[0], masses[0] = 0, 1
    inside = 1 + 0.2 * (1 - np.exp(-radius / 0.5))
    fast = np.sqrt(inside / np.sqrt(radius**2 + SOFT**2))
    speeds = np.stack([-np.sin(angle) * fast, np.cos(angle) * fast, np.zeros(stars)], -1)
    speeds[0] = 0
    turn = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    return places @ turn.T + center, speeds @ turn.T + speed, masses


def start(stars):
    rng = np.random.default_rng(0)
    one = galaxy(rng, stars // 2, [-2, -0.5, 0], [0.45, 0, 0], 0.3)
    two = galaxy(rng, stars // 2, [2, 0.5, 0], [-0.45, 0, 0], -0.9)
    return [np.concatenate(pair).astype(np.float32) for pair in zip(one, two)]


def draw(places, width=78, height=24):
    shown, _, _ = np.histogram2d(-places[:, 1], places[:, 0], (height, width), ((-3, 3), (-4.5, 4.5)))
    return "\n".join("".join(" .:+*#@"[min(6, int(np.ceil(np.log2(n + 1))))] for n in row) for row in shown)


if __name__ == "__main__":
    import borrowgpu

    parser = argparse.ArgumentParser()
    parser.add_argument("--code")
    parser.add_argument("--url")
    parser.add_argument("--stars", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=1000)
    options = parser.parse_args()
    places, speeds, masses = start(options.stars)
    gpu = borrowgpu.connect(options.code, options.url, name="BorrowGPU example: galaxies")
    print(gpu, draw(places), sep="\n")
    state = (places, speeds, gpu.run(pull, places, masses))
    state, report = gpu.loop(step, state, options.steps, masses, np.float32(0.005), label="Galaxies")
    seconds, energy = gpu.last["milliseconds"] / 1000, report["energy"]
    print(draw(gpu.get(state[0])))
    print(f"{options.steps} steps in {seconds:.1f} s: {options.stars**2 * options.steps / seconds / 1e9:.1f} billion pairs of stars per second")
    print(f"The energy changed by {abs(energy[-1] / energy[0] - 1):.2%}")
    gpu.close()
