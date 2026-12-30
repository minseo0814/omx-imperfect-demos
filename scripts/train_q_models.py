"""Re-train selected Study 2 cells and save their weights for viewing and videos.

Checks that the re-trained policy reproduces the logged evaluation outcomes.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omx_il.env import PickPlaceEnv  # noqa: E402
from omx_il.policy import collect_teleop_demos, run_policy, train_policy  # noqa: E402
from omx_il.quality import consistency_weights  # noqa: E402
from scripts.run_quality import HORIZON, RATES  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'runs_q_models')


def train_cell(args):
    method, rate, seed = args
    torch.set_num_threads(1)
    demos, flags, *_ = collect_teleop_demos(200, rate, seed=300 + 10 * seed + RATES.index(rate))
    labels = np.concatenate([demo[2] for demo in demos])
    used, weights = demos, None
    if method in ('ours', 'ours_median'):
        weights = consistency_weights(demos, HORIZON, gate=False, tau_scale=3.0,
                                      support=1 if method == 'ours' else 0)[0]
    elif method == 'oracle_demo':
        used = [demo for demo, flag in zip(demos, flags) if not flag]
    elif method == 'oracle_harm':
        weights = (labels != 1).astype(np.float32)
    policy, _ = train_policy(used, HORIZON, seed, weights=weights)
    name = f'{method}_p{rate}_s{seed}'
    torch.save(policy.state_dict(), os.path.join(OUT, f'{name}.pt'))
    tasks = np.load(os.path.join(ROOT, 'eval', 'eval_tasks.npy'))
    env = PickPlaceEnv()
    outcomes = [run_policy(policy, env, task[:2], task[2:])[0] for task in tasks]
    logged_path = os.path.join(ROOT, 'runs_q', f'{name}.json')
    logged = json.load(open(logged_path))['outcomes'] if os.path.exists(logged_path) else None
    same = None if logged is None else sum(a == b for a, b in zip(outcomes, logged))
    return name, outcomes.count('success'), same


def main():
    os.makedirs(OUT, exist_ok=True)
    cells = [(m, 0.9, 0) for m in ('oracle_demo', 'uniform', 'ours', 'ours_median')]
    with Pool(4) as pool:
        for name, success, same in pool.imap_unordered(train_cell, cells):
            print(name, f'{success}/200', 'matches log on', same, 'of 200', flush=True)


if __name__ == '__main__':
    main()
