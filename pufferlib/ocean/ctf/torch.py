"""
MAPPO policy for PufferLib CTF (3v3).

Architecture
------------
  obs[:LOCAL_OBS_SIZE]  (61)  -> Actor  MLP -> 17 action logits
  obs[LOCAL_OBS_SIZE:]  (56)  -> Critic MLP -> scalar value

Two hidden layers of 256 units with ReLU activations.
Orthogonal weight initialization (standard for RL) to avoid
early saturation and keep gradients healthy.
"""

import torch
import torch.nn as nn
import pufferlib
import pufferlib.pytorch

LOCAL_OBS_SIZE    = 61
GLOBAL_STATE_SIZE = 56
NUM_ACTIONS       = 17


def _mlp(in_size, hidden, out_size, layers=2):
    """ReLU-activated MLP. Orthogonal init on all weight matrices."""
    sizes = [in_size] + [hidden] * layers + [out_size]
    parts = []
    for i in range(len(sizes) - 1):
        linear = nn.Linear(sizes[i], sizes[i + 1])
        # Orthogonal init: gain=sqrt(2) for ReLU hidden layers, gain=0.01 for output
        gain = (2.0 ** 0.5) if i < len(sizes) - 2 else 0.1   # was 0.01
        nn.init.orthogonal_(linear.weight, gain=gain)
        nn.init.zeros_(linear.bias)
        parts.append(linear)
        if i < len(sizes) - 2:
            parts.append(nn.ReLU())
    return nn.Sequential(*parts)


class Actor(nn.Module):
    """Decentralized actor: local obs -> action logits."""
    def __init__(self, hidden_size=256, layers=2):
        super().__init__()
        self.net = _mlp(LOCAL_OBS_SIZE, hidden_size, NUM_ACTIONS, layers=layers)

    def forward(self, local_obs):
        return self.net(local_obs)


class CentralizedCritic(nn.Module):
    """Centralized critic: global state -> scalar value."""
    def __init__(self, hidden_size=256, layers=2):
        super().__init__()
        # Value head uses gain=1.0 (not 0.01) — we want the critic to
        # output a reasonable scale from the start, not near-zero values.
        sizes = [GLOBAL_STATE_SIZE] + [hidden_size] * layers + [1]
        parts = []
        for i in range(len(sizes) - 1):
            linear = nn.Linear(sizes[i], sizes[i + 1])
            gain = (2.0 ** 0.5) if i < len(sizes) - 2 else 1.0
            nn.init.orthogonal_(linear.weight, gain=gain)
            nn.init.zeros_(linear.bias)
            parts.append(linear)
            if i < len(sizes) - 2:
                parts.append(nn.ReLU())
        self.net = nn.Sequential(*parts)

    def forward(self, global_state):
        return self.net(global_state)


class MAPPOPolicy(nn.Module):
    """
    MAPPO policy compatible with the PufferLib training loop.

    Parameters
    ----------
    env         : driver env (obs/action space verification)
    hidden_size : width of hidden layers (default 256)
    layers      : number of hidden layers (default 2)
    """

    def __init__(self, env, hidden_size=256, layers=2):
        super().__init__()
        expected = LOCAL_OBS_SIZE + GLOBAL_STATE_SIZE
        actual   = env.single_observation_space.shape[0]
        assert actual == expected, (
            f"MAPPOPolicy: expected obs {expected}, got {actual}. "
            f"Check LOCAL_OBS_SIZE / GLOBAL_STATE_SIZE in ctf.h vs torch.py."
        )
        assert env.single_action_space.n == NUM_ACTIONS, (
            f"MAPPOPolicy: expected {NUM_ACTIONS} actions, got {env.single_action_space.n}."
        )

        self.actor  = Actor(hidden_size, layers)
        self.critic = CentralizedCritic(hidden_size, layers)
        self.hidden_size = 0   # PufferLib compatibility (non-recurrent)

    def _split(self, obs):
        return obs[..., :LOCAL_OBS_SIZE], obs[..., LOCAL_OBS_SIZE:]

    def forward(self, obs, state):
        local_obs, global_state = self._split(obs)
        logits = self.actor(local_obs)
        value  = self.critic(global_state)
        return logits, value

    forward_eval = forward