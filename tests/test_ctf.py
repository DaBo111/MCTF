"""Verify blue/red observation and reward symmetry in CTF."""

import numpy as np
from pufferlib.ocean.ctf.ctf import CTF

NUM_AGENTS = 4
OBS_SIZE = 45


def test_reset_symmetry():
    """At reset, mirror pairs (0,2) and (1,3) must have identical obs."""
    env = CTF(num_envs=1)
    obs, _ = env.reset()
    obs = obs.reshape(NUM_AGENTS, OBS_SIZE)

    for a, b in [(0, 2), (1, 3)]:
        np.testing.assert_allclose(
            obs[a], obs[b], atol=1e-5,
            err_msg=f"Agent {a} (blue) and {b} (red) obs differ at reset",
        )


def test_gameplay_symmetry(num_steps=2000, obs_tol=1e-3, rew_tol=1e-6):
    """With mirrored actions, obs and rewards stay symmetric during play."""
    env = CTF(num_envs=1)
    env.reset()

    max_obs_diff = 0.0
    for step in range(num_steps):
        actions = np.random.randint(0, 17, size=NUM_AGENTS)
        actions[2] = actions[0]
        actions[3] = actions[1]

        obs, rew, terms, truncs, info = env.step(actions)
        obs = obs.reshape(NUM_AGENTS, OBS_SIZE)
        rew = rew.reshape(NUM_AGENTS)

        for a, b in [(0, 2), (1, 3)]:
            diff = np.abs(obs[a] - obs[b]).max()
            max_obs_diff = max(max_obs_diff, diff)
            assert abs(rew[a] - rew[b]) < rew_tol, (
                f"Step {step}: reward mismatch agent {a}={rew[a]:.6f} "
                f"vs agent {b}={rew[b]:.6f}"
            )

    assert max_obs_diff < obs_tol, (
        f"Max obs diff {max_obs_diff:.6f} exceeds tolerance {obs_tol}"
    )


if __name__ == "__main__":
    test_reset_symmetry()
    print("PASS: reset symmetry")
    test_gameplay_symmetry()
    print("PASS: gameplay symmetry")
