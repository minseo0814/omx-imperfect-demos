"""Demonstration collection, behaviour cloning and evaluation."""

import numpy as np
import torch
from torch import nn

from omx_il.env import EPISODE_STEPS, PickPlaceEnv, sample_task
from omx_il.expert import ScriptedExpert

OBS_DIM = 13
ACT_DIM = 5


def collect_demos(count, seed=7):
    """Roll out the scripted expert and keep successful episodes."""
    env = PickPlaceEnv()
    expert = ScriptedExpert(env)
    rng = np.random.default_rng(seed)
    demos, tasks, failures = [], [], 0
    while len(demos) < count:
        cube, target = sample_task(rng)
        obs = env.reset(cube, target)
        expert.reset()
        observations, actions = [], []
        for _ in range(EPISODE_STEPS):
            action = expert.act(obs, env.data.qpos[:4])
            observations.append(obs)
            actions.append(action)
            obs = env.step(action)
        if env.outcome() == 'success':
            demos.append((np.array(observations), np.array(actions)))
            tasks.append(np.concatenate([cube, target]))
        else:
            failures += 1
    return demos, np.array(tasks), failures


class MlpPolicy(nn.Module):
    """Two hidden layers; outputs a chunk of `horizon` actions."""

    def __init__(self, horizon, gripper_bce=False):
        super().__init__()
        self.horizon = horizon
        self.gripper_bce = gripper_bce
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, ACT_DIM * horizon),
        )
        self.register_buffer('obs_mean', torch.zeros(OBS_DIM))
        self.register_buffer('obs_std', torch.ones(OBS_DIM))
        self.register_buffer('act_mean', torch.zeros(ACT_DIM))
        self.register_buffer('act_std', torch.ones(ACT_DIM))

    def raw(self, obs):
        out = self.net((obs - self.obs_mean) / self.obs_std)
        return out.view(-1, self.horizon, ACT_DIM)

    def forward(self, obs):
        raw = self.raw(obs)
        action = raw * self.act_std + self.act_mean
        if self.gripper_bce:
            action = torch.cat([action[..., :4], torch.sigmoid(raw[..., 4:])], dim=-1)
        return action


def build_dataset(demos, horizon):
    obs_rows, act_rows = [], []
    for demo in demos:
        observations, actions = demo[0], demo[1]
        length = len(actions)
        for t in range(length):
            index = np.minimum(np.arange(t, t + horizon), length - 1)
            obs_rows.append(observations[t])
            act_rows.append(actions[index])
    return np.array(obs_rows, np.float32), np.array(act_rows, np.float32)


def train_policy(demos, horizon, seed, steps=20000, batch=256, lr=1e-3, gripper_bce=False,
                 weights=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    obs, act = build_dataset(demos, horizon)
    policy = MlpPolicy(horizon, gripper_bce)
    flat = act.reshape(-1, ACT_DIM)
    policy.obs_mean[:] = torch.tensor(obs.mean(0))
    policy.obs_std[:] = torch.tensor(obs.std(0) + 1e-6)
    policy.act_mean[:] = torch.tensor(flat.mean(0))
    policy.act_std[:] = torch.tensor(flat.std(0) + 1e-6)
    obs_t, act_t = torch.tensor(obs), torch.tensor(act)
    weight_t = torch.ones(len(obs)) if weights is None else torch.tensor(weights, dtype=torch.float32)
    optimiser = torch.optim.Adam(policy.parameters(), lr=lr)
    scale = policy.act_std
    losses = []
    for step in range(steps):
        index = torch.from_numpy(rng.integers(0, len(obs_t), size=batch))
        if gripper_bce:
            raw = policy.raw(obs_t[index])
            target = act_t[index]
            joints = raw[..., :4] * scale[:4] + policy.act_mean[:4]
            loss = (((joints - target[..., :4]) / scale[:4]) ** 2).mean()
            loss = loss + nn.functional.binary_cross_entropy_with_logits(
                raw[..., 4], target[..., 4])
        else:
            pred = policy(obs_t[index])
            per_sample = (((pred - act_t[index]) / scale) ** 2).mean(dim=(1, 2))
            w = weight_t[index]
            loss = (per_sample * w).sum() / w.sum().clamp_min(1e-8)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step % 1000 == 0 or step == steps - 1:
            losses.append((step, float(loss.detach())))
    return policy, losses


def run_policy(policy, env, cube, target, ensemble_k=0.1, joint_noise=0.0,
               obs_delay=0, noise_seed=0, record=False, first_only=False):
    """Roll out one episode; chunked policies use temporal ensembling."""
    obs = env.reset(cube, target, joint_noise, obs_delay, noise_seed)
    horizon = policy.horizon
    buffer = np.full((EPISODE_STEPS + horizon, horizon, ACT_DIM), np.nan)
    frames = []
    with torch.no_grad():
        for t in range(EPISODE_STEPS):
            chunk = policy(torch.tensor(obs, dtype=torch.float32)[None])[0].numpy()
            if first_only:
                obs = env.step(chunk[0])
                continue
            for i in range(horizon):
                buffer[t + i, i] = chunk[i]
            candidates = buffer[t]
            ages = np.arange(horizon)
            valid = ~np.isnan(candidates[:, 0])
            weights = np.exp(-ensemble_k * (ages[valid].max() - ages[valid]))
            action = (candidates[valid] * weights[:, None]).sum(0) / weights.sum()
            obs = env.step(action)
            if record:
                frames.append(env.data.qpos.copy())
    return env.outcome(), frames


def wilson(successes, trials, z=1.96):
    if trials == 0:
        return 0.0, 0.0
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return centre - half, centre + half


def collect_teleop_demos(count, mistake_rate, seed=11, max_steps=None):
    """Teleop-like demos; a `mistake_rate` share of episodes carries 1-2 mistakes.

    Returns demos as (observations, actions, labels) and a per-demo corrupted flag.
    Only episodes the operator completes successfully are kept.
    """
    from omx_il.operator import MISTAKES, TeleopOperator
    env = PickPlaceEnv()
    rng = np.random.default_rng(seed)
    operator = TeleopOperator(env, rng)
    corrupted_count = int(round(count * mistake_rate))
    flags = np.array([True] * corrupted_count + [False] * (count - corrupted_count))
    rng.shuffle(flags)
    demos, tasks, kinds, failures = [], [], [], 0
    for flag in flags:
        while True:
            cube, target = sample_task(rng)
            mistakes = ()
            if flag:
                size = rng.integers(1, 3)
                mistakes = tuple(rng.choice(MISTAKES, size=size, replace=False))
            operator.set_mistakes(mistakes)
            obs = env.reset(cube, target)
            operator.reset()
            observations, actions, labels = [], [], []
            for _ in range(max_steps or EPISODE_STEPS):
                action, label = operator.act(obs, env.data.qpos[:4])
                observations.append(obs)
                actions.append(action)
                labels.append(label)
                obs = env.step(action)
            if env.outcome() == 'success':
                break
            failures += 1
        demos.append((np.array(observations), np.array(actions), np.array(labels)))
        tasks.append(np.concatenate([cube, target]))
        kinds.append(mistakes)
    return demos, flags, np.array(tasks), kinds, failures
