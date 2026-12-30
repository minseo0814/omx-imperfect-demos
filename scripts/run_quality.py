"""Study 2: mistake rate x data-quality method x training seed, evaluated once."""

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omx_il.env import PickPlaceEnv  # noqa: E402
from omx_il.policy import collect_teleop_demos, run_policy, train_policy  # noqa: E402
from omx_il.quality import consistency_weights, loss_filter_demos  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'runs_q')
RATES = [0.0, 0.3, 0.6, 0.9]
METHODS = ['uniform', 'loss_filter', 'ours', 'ours_median',
           'oracle_demo', 'oracle_harm', 'oracle_harm_rec']
SEEDS = [0, 1, 2]
HORIZON = 8


def auroc(score, positive):
    rank = np.empty(len(score))
    rank[np.argsort(score, kind='stable')] = np.arange(len(score))
    n1 = positive.sum()
    n0 = len(positive) - n1
    return float((rank[positive].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)) if n1 and n0 else None


def run_cell(args):
    rate, method, seed = args
    torch.set_num_threads(1)
    start = time.time()
    demos, flags, _, kinds, failures = collect_teleop_demos(
        200, rate, seed=300 + 10 * seed + RATES.index(rate))
    labels = np.concatenate([demo[2] for demo in demos])
    used, weights, detection = demos, None, None
    if method == 'loss_filter':
        first, _ = train_policy(demos, HORIZON, seed)
        used, _ = loss_filter_demos(demos, first, HORIZON, rate)
    elif method in ('ours', 'ours_median'):
        weights = consistency_weights(demos, HORIZON, gate=False, tau_scale=3.0,
                                      support=1 if method == 'ours' else 0)[0]
        keep = labels != 2
        detection = auroc(1.0 - weights[keep], labels[keep] == 1)
    elif method == 'oracle_demo':
        used = [demo for demo, flag in zip(demos, flags) if not flag]
    elif method == 'oracle_harm':
        weights = (labels != 1).astype(np.float32)
    elif method == 'oracle_harm_rec':
        weights = (labels == 0).astype(np.float32)
    policy, losses = train_policy(used, HORIZON, seed, weights=weights)
    tasks = np.load(os.path.join(ROOT, 'eval', 'eval_tasks.npy'))
    env = PickPlaceEnv()
    outcomes = [run_policy(policy, env, task[:2], task[2:])[0] for task in tasks]
    result = {
        'rate': rate, 'method': method, 'seed': seed, 'outcomes': outcomes,
        'success': outcomes.count('success'), 'demos_used': len(used),
        'operator_failures': failures, 'detection_auroc': detection,
        'mean_weight': None if weights is None else {
            name: float(weights[labels == code].mean()) if (labels == code).any() else None
            for code, name in enumerate(('clean', 'harmful', 'recovery'))},
        'losses': losses, 'total_sec': round(time.time() - start, 1),
    }
    with open(os.path.join(OUT, f'{method}_p{rate}_s{seed}.json'), 'w') as handle:
        json.dump(result, handle)
    return rate, method, seed, result['success']


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(rate, method, seed) for seed in SEEDS for rate in RATES for method in METHODS
            if rate > 0 or method in ('uniform', 'ours')]
    jobs = [job for job in jobs if not os.path.exists(
        os.path.join(OUT, f'{job[1]}_p{job[0]}_s{job[2]}.json'))]
    # Slowest jobs first so the pool drains evenly.
    jobs.sort(key=lambda job: job[1] != 'loss_filter')
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10) as pool:
        for rate, method, seed, success in pool.imap_unordered(run_cell, jobs):
            print(time.strftime('%H:%M'), rate, method, seed, f'{success}/200', flush=True)


if __name__ == '__main__':
    main()
