"""Robustness sweep on the N = 300 models: joint noise and observation delay."""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omx_il.env import PickPlaceEnv  # noqa: E402
from omx_il.policy import MlpPolicy, run_policy  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICIES = {'single': 1, 'chunk8': 8}
NOISE = [0.0, 0.01, 0.02, 0.05]
DELAY = [0, 1, 2, 4]


def run(args):
    name, seed, factor, level = args
    torch.set_num_threads(1)
    policy = MlpPolicy(POLICIES[name])
    policy.load_state_dict(torch.load(os.path.join(ROOT, 'runs', f'{name}_n300_s{seed}.pt')))
    policy.eval()
    tasks = np.load(os.path.join(ROOT, 'eval', 'eval_tasks.npy'))
    env = PickPlaceEnv()
    outcomes = []
    for index, task in enumerate(tasks):
        noise = level if factor == 'noise' else 0.0
        delay = level if factor == 'delay' else 0
        outcomes.append(run_policy(policy, env, task[:2], task[2:], joint_noise=noise,
                                   obs_delay=delay, noise_seed=1000 + index)[0])
    return {'policy': name, 'seed': seed, 'factor': factor, 'level': level,
            'success': outcomes.count('success'), 'outcomes': outcomes}


def main():
    jobs = [(name, seed, 'noise', level) for name in POLICIES for seed in (0, 1, 2)
            for level in NOISE]
    jobs += [(name, seed, 'delay', level) for name in POLICIES for seed in (0, 1, 2)
             for level in DELAY if level > 0]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10) as pool:
        results = pool.map(run, jobs)
    with open(os.path.join(ROOT, 'runs', 'robustness.json'), 'w') as handle:
        json.dump(results, handle)
    for item in results:
        print(item['policy'], item['seed'], item['factor'], item['level'], item['success'])


if __name__ == '__main__':
    main()
