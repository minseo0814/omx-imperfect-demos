"""Exploratory ablations E1 (no temporal ensembling) and E2 (BCE gripper head)."""

import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omx_il.env import PickPlaceEnv  # noqa: E402
from omx_il.policy import MlpPolicy, run_policy, train_policy  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COUNTS = [30, 100, 300]


def run(args):
    kind, count, seed = args
    torch.set_num_threads(1)
    tasks = np.load(os.path.join(ROOT, 'eval', 'eval_tasks.npy'))
    env = PickPlaceEnv()
    if kind == 'E1_chunk8_first_only':
        policy = MlpPolicy(8)
        policy.load_state_dict(torch.load(os.path.join(ROOT, 'runs', f'chunk8_n{count}_s{seed}.pt')))
        policy.eval()
        outcomes = [run_policy(policy, env, t[:2], t[2:], first_only=True)[0] for t in tasks]
    else:
        with open(os.path.join(ROOT, 'runs', 'demos.pkl'), 'rb') as handle:
            demos = pickle.load(handle)['demos'][:count]
        policy, _ = train_policy(demos, 1, seed, gripper_bce=True)
        torch.save(policy.state_dict(), os.path.join(ROOT, 'runs', f'single_bce_n{count}_s{seed}.pt'))
        policy.eval()
        outcomes = [run_policy(policy, env, t[:2], t[2:])[0] for t in tasks]
    result = {'kind': kind, 'demos': count, 'seed': seed, 'outcomes': outcomes,
              'success': outcomes.count('success')}
    print(kind, count, seed, result['success'], flush=True)
    return result


def main():
    jobs = [(kind, count, seed) for kind in ('E1_chunk8_first_only', 'E2_single_bce')
            for count in COUNTS for seed in (0, 1, 2)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        results = pool.map(run, jobs)
    with open(os.path.join(ROOT, 'runs', 'ablation.json'), 'w') as handle:
        json.dump(results, handle)


if __name__ == '__main__':
    main()
