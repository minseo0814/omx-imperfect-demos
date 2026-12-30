"""Main grid: demonstrations x policy type x training seed, evaluated once."""

import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omx_il.env import PickPlaceEnv  # noqa: E402
from omx_il.policy import collect_demos, run_policy, train_policy  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_COUNTS = [10, 30, 100, 300]
POLICIES = {'single': 1, 'chunk8': 8}
SEEDS = [0, 1, 2]


def run_cell(args):
    name, horizon, count, seed = args
    torch.set_num_threads(1)
    with open(os.path.join(ROOT, 'runs', 'demos.pkl'), 'rb') as handle:
        demos = pickle.load(handle)['demos'][:count]
    tasks = np.load(os.path.join(ROOT, 'eval', 'eval_tasks.npy'))
    start = time.time()
    policy, losses = train_policy(demos, horizon, seed)
    train_sec = time.time() - start
    torch.save(policy.state_dict(), os.path.join(ROOT, 'runs', f'{name}_n{count}_s{seed}.pt'))
    env = PickPlaceEnv()
    outcomes = [run_policy(policy, env, task[:2], task[2:])[0] for task in tasks]
    result = {
        'policy': name, 'demos': count, 'seed': seed, 'outcomes': outcomes,
        'success': outcomes.count('success'), 'losses': losses,
        'train_sec': round(train_sec, 1), 'total_sec': round(time.time() - start, 1),
    }
    with open(os.path.join(ROOT, 'runs', f'{name}_n{count}_s{seed}.json'), 'w') as handle:
        json.dump(result, handle)
    return name, count, seed, result['success']


def main():
    os.makedirs(os.path.join(ROOT, 'runs'), exist_ok=True)
    demo_path = os.path.join(ROOT, 'runs', 'demos.pkl')
    if not os.path.exists(demo_path):
        demos, train_tasks, failures = collect_demos(max(DEMO_COUNTS))
        eval_tasks = np.load(os.path.join(ROOT, 'eval', 'eval_tasks.npy'))
        gaps = np.linalg.norm(eval_tasks[:, None, :] - train_tasks[None, :, :], axis=2)
        overlap = {'expert_failures': failures,
                   'min_task_distance_m': float(gaps.min()),
                   'eval_tasks_within_5mm_of_a_train_task': int((gaps.min(1) < 0.005).sum())}
        with open(demo_path, 'wb') as handle:
            pickle.dump({'demos': demos, 'tasks': train_tasks}, handle)
        with open(os.path.join(ROOT, 'runs', 'overlap.json'), 'w') as handle:
            json.dump(overlap, handle, indent=1)
        print('demos ready', overlap, flush=True)
    jobs = [(name, horizon, count, seed) for count in DEMO_COUNTS
            for name, horizon in POLICIES.items() for seed in SEEDS]
    jobs = [job for job in jobs if not os.path.exists(
        os.path.join(ROOT, 'runs', f'{job[0]}_n{job[2]}_s{job[3]}.json'))]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        for name, count, seed, success in pool.imap_unordered(run_cell, jobs):
            print(time.strftime('%H:%M'), name, count, seed, f'{success}/200', flush=True)


if __name__ == '__main__':
    main()
