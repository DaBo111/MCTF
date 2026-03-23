"""
PufferLib CTF – minimal Capture-The-Flag environment (3v3)
reimplementing core PyQuaticus mechanics in C for speed.

Field: 160 m × 80 m, two teams of 3 agents each (indices 0-2 blue, 3-5 red).
Human keyboard control overrides red agents 3 (arrow keys) and 4 (WASD).

Play manually:
    python ctf.py              # toggle human override with SPACE in the window
Train (placeholder):
    python ctf.py --train
"""

import numpy as np
import gymnasium

import pufferlib
from pufferlib.ocean.ctf import binding

NUM_AGENTS        = 6
LOCAL_OBS_SIZE    = 61   # per-agent local obs (actor input)
GLOBAL_STATE_SIZE = 56   # env-wide global state (centralized critic input)
OBS_SIZE          = LOCAL_OBS_SIZE + GLOBAL_STATE_SIZE   # 117: what the env outputs per agent
NUM_ACTIONS       = 17


class CTF(pufferlib.PufferEnv):
    """3v3 Capture-The-Flag PufferEnv backed by a C implementation."""

    def __init__(
        self,
        num_envs=1,
        render_mode=None,
        buf=None,
        seed=0,
        field_w=160.0,          # spec: 160 m × 80 m
        field_h=80.0,
        max_speed=2.0,
        dt=0.1,
        sim_speedup=8,
        catch_radius=10.0,      # flag grab + tagging distance (m)
        home_radius=5.0,        # untag / capture distance; 10 m diameter per spec
        flag_keepout=3.0,
        tagging_cooldown=10.0,
        max_score=3,
        max_time=600.0,         # spec: 10 minutes = 600 s
        report_interval=32,
    ):
        self.single_observation_space = gymnasium.spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_SIZE,), dtype=np.float32
        )
        self.single_action_space = gymnasium.spaces.Discrete(NUM_ACTIONS)
        self.num_agents = num_envs * NUM_AGENTS
        self.render_mode = render_mode
        self.report_interval = report_interval
        self.tick = 0

        super().__init__(buf)

        self.c_envs = binding.vec_init(
            self.observations,
            self.actions,
            self.rewards,
            self.terminals,
            self.truncations,
            num_envs,
            seed,
            field_w=field_w,
            field_h=field_h,
            max_speed=max_speed,
            dt=dt,
            sim_speedup=sim_speedup,
            catch_radius=catch_radius,
            home_radius=home_radius,
            flag_keepout=flag_keepout,
            tagging_cooldown=tagging_cooldown,
            max_score=max_score,
            max_time=max_time,
        )

    def reset(self, seed=0):
        self.tick = 0
        binding.vec_reset(self.c_envs, seed)
        return self.observations, []

    def step(self, actions):
        self.actions[:] = actions
        self.tick += 1
        binding.vec_step(self.c_envs)

        info = []
        if self.tick % self.report_interval == 0:
            info.append(binding.vec_log(self.c_envs))

        return (
            self.observations,
            self.rewards,
            self.terminals,
            self.truncations,
            info,
        )

    def render(self):
        binding.vec_render(self.c_envs, 0)

    def close(self):
        binding.vec_close(self.c_envs)


def play():
    """Interactive play: press SPACE in the window to toggle human override.
    Arrow keys control red agent 3; WASD controls red agent 4.
    All other agents act randomly."""
    env = CTF(num_envs=1, render_mode="human")
    obs, _ = env.reset()

    while True:
        # render() processes keyboard input; c_step uses it to override
        # red agents 3 and 4 when human override is enabled (toggled by SPACE).
        env.render()

        actions = np.random.randint(0, NUM_ACTIONS, size=NUM_AGENTS)
        obs, rew, terms, truncs, info = env.step(actions)

        if info:
            for log in info:
                if log:
                    print(log)

    env.close()


def test_performance(timeout=10, atn_cache=1024):
    env = CTF(num_envs=1000)
    env.reset()
    tick = 0

    actions = np.random.randint(0, NUM_ACTIONS, (atn_cache, env.num_agents))

    import time
    start = time.time()
    while time.time() - start < timeout:
        atn = actions[tick % atn_cache]
        env.step(atn)
        tick += 1

    print(f'SPS: {env.num_agents * tick / (time.time() - start):.2f}')


if __name__ == '__main__':
    test_performance()