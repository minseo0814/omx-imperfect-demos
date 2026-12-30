"""Watch a policy or the expert solve tasks live in the MuJoCo viewer window.

    python scripts/view_live.py expert
    python scripts/view_live.py chunk8_n300_s0      # any runs/<name>.pt
    python scripts/view_live.py teleop              # teleop-like demos with mistakes
"""

import os
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omx_il.env import CONTROL_DT, EPISODE_STEPS, PickPlaceEnv, sample_task  # noqa: E402
from omx_il.expert import ScriptedExpert  # noqa: E402
from omx_il.operator import MISTAKES, TeleopOperator  # noqa: E402
from omx_il.policy import ACT_DIM, MlpPolicy  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_policy(name):
    path = os.path.join(ROOT, 'runs', f'{name}.pt')
    if not os.path.exists(path):
        path = os.path.join(ROOT, 'runs_q_models', f'{name}.pt')
    state = torch.load(path)
    horizon = state['net.4.weight'].shape[0] // ACT_DIM
    policy = MlpPolicy(horizon, gripper_bce='bce' in name)
    policy.load_state_dict(state)
    policy.eval()
    return policy


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'expert'
    env = PickPlaceEnv()
    rng = np.random.default_rng(int(time.time()))
    policy = None if name in ('expert', 'teleop') else load_policy(name)
    actor = TeleopOperator(env, rng) if name == 'teleop' else ScriptedExpert(env)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.12, 0.0, 0.05]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.6, 215, -25
        while viewer.is_running():
            cube, target = sample_task(rng)
            obs = env.reset(cube, target)
            actor.reset()
            if name == 'teleop':
                mistakes = tuple(rng.choice(MISTAKES, size=rng.integers(1, 3), replace=False))
                actor.set_mistakes(mistakes)
                print('mistakes:', ', '.join(mistakes), flush=True)
            horizon = policy.horizon if policy else 1
            buffer = np.full((EPISODE_STEPS + horizon, horizon, ACT_DIM), np.nan)
            for t in range(EPISODE_STEPS):
                tick = time.time()
                if policy is None:
                    action = actor.act(obs, env.data.qpos[:4])
                    action = action[0] if isinstance(action, tuple) else action
                else:
                    with torch.no_grad():
                        chunk = policy(torch.tensor(obs, dtype=torch.float32)[None])[0].numpy()
                    for i in range(horizon):
                        buffer[t + i, i] = chunk[i]
                    valid = ~np.isnan(buffer[t][:, 0])
                    ages = np.arange(horizon)[valid]
                    weights = np.exp(-0.1 * (ages.max() - ages))
                    action = (buffer[t][valid] * weights[:, None]).sum(0) / weights.sum()
                obs = env.step(action)
                viewer.sync()
                if not viewer.is_running():
                    return
                time.sleep(max(0.0, CONTROL_DT - (time.time() - tick)))
            print('result:', env.outcome(), flush=True)
            time.sleep(1.0)


if __name__ == '__main__':
    main()
