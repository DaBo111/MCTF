# Multi-Agent Capture-the-Flag (MARL on PufferLib)

![Capture-the-Flag arena](puffer_ctf.png)

Multi-agent reinforcement learning for a **3v3 marine Capture-the-Flag** game. Two teams of autonomous boats each try to grab the other team's flag and bring it back to one of their own home bases. Along the way they tag opponents who cross into their half.

This is a course project for **APM_5DA01_TP** (multi-agent systems, Institut Polytechnique de Paris). It starts from the course's [`05-pufferquaticus`](https://codeberg.org/bakirtzis/APM_5DA01_TP/src/branch/main/05-pufferquaticus) starter: [PufferLib](https://github.com/PufferAI/PufferLib) with `puffer_ctf`, a simplified 2v2 reimplementation of [PyQuaticus](https://github.com/mit-ll-trusted-autonomy/pyquaticus) in C. I extended the game to full 3v3 rules, trained it with MAPPO and shaped the rewards. Because the environment is written in C, it is fast: the course reports about 80k steps per second on a laptop for the 2v2 starter.

## Demo
https://github.com/user-attachments/assets/3818f1b9-4eea-46c2-ada6-cc2a35f02162
[`DEMO.mp4`](DEMO.mp4) (23 MB) is a recorded evaluation run. GitHub doesn't play videos stored in a repo inline, so download it or open it from the file view.

To watch a policy yourself, see [Training and evaluation](#training-and-evaluation).

## What I changed

These are the changes compared with the starter. Everything else is identical to it.

**Game rules** (`pufferlib/ocean/ctf/`: `ctf.h`, `ctf.py`, `ctf.c`, `binding.c`)
- 3v3 (6 agents) instead of 2v2
- a 160 × 80 m field (was 100 × 50 m) and 10-minute games (was 5 minutes)
- two corner home bases per team, and capturing the flag means bringing it back to one of your own bases (5 m radius)
- each flag starts 3/4 of the way into its team's half
- going out of bounds teleports the agent to its closest home base (it counts as a tag and drops the flag), instead of just slowing it down
- tagged agents drive back to their closest home base
- the human override (press SPACE in the evaluation window) controls red agents 3 (arrow keys) and 4 (WASD)

**MAPPO** (`pufferlib/ocean/torch.py`, `pufferlib/config/ocean/ctf.ini`)
- Each agent observes 61 local features (the starter had 45) plus a 56-float global state: positions, headings, speeds and status of all 6 agents, both flags, and the score.
- `MAPPOPolicy` has two parts: a decentralised actor (an MLP on the local features) and a centralised critic (an MLP on the global state). It replaces the starter's recurrent policy.
- Training uses standard PPO hyperparameters (learning rate 3e-4, γ 0.99, GAE λ 0.95, clip 0.2) instead of the starter's tuned values, with a budget of up to 1B steps.

**Reward shaping** (`compute_rewards` in `ctf.h`)
- The sparse rewards stay: a flag grab gives ±0.25 and a capture ±1. The out-of-bounds penalty drops from −1 to −0.25.
- New dense terms reward approaching the opponent's flag, carrying it back home, evading the nearest opponent while carrying it, and pressuring opponents on your own side.
- A new penalty applies for loitering in the opponent's half once a teammate already has the flag.

**Other**
- `pufferlib/pufferl.py` forces `num_envs = 1`.
- `pufferlib/ocean/ctf/torch.py` holds a copy of the MAPPO policy classes; the copy in `pufferlib/ocean/torch.py` is the one that gets loaded.

## Setup

```bash
uv venv
uv pip install -e .
source .venv/bin/activate
python setup.py build_ext --inplace --force
```

Play the environment by hand (press SPACE in the window to toggle the human override):

```bash
puffer eval puffer_ctf --train.device cpu
```

## Training and evaluation

```bash
puffer train puffer_ctf --train.device cpu --wandb

puffer eval puffer_ctf --train.device cpu --load-model-path latest
puffer eval puffer_ctf --train.device cpu --wandb --load-id <wandb_run_id>
```

Hyperparameters live in `pufferlib/config/ocean/ctf.ini`. Use `--train.device cuda` if you have a GPU.

## Troubleshooting

- If the evaluation window fails to render (e.g. on WSL or a machine without a GPU), run with `LIBGL_ALWAYS_SOFTWARE=1`.

## Credits

- [APM_5DA01_TP course materials](https://codeberg.org/bakirtzis/APM_5DA01_TP) (`05-pufferquaticus`): the starter environment and the assignment
- [PufferLib](https://github.com/PufferAI/PufferLib) by PufferAI (MIT license, see `LICENSE`): the training framework and the code base
- [PyQuaticus](https://github.com/mit-ll-trusted-autonomy/pyquaticus) by MIT Lincoln Laboratory: the original Capture-the-Flag environment
