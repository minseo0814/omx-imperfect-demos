"""Study 3: confirm the median-consensus weight on fresh seeds (see study3/DECISIONS.md)."""

import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scripts.run_quality as study  # noqa: E402

study.OUT = os.path.join(study.ROOT, 'runs_c')
RATES = [0.6, 0.9]
METHODS = ['uniform', 'ours', 'ours_median', 'oracle_harm']
SEEDS = [3, 4, 5]


def main():
    os.makedirs(study.OUT, exist_ok=True)
    jobs = [(rate, method, seed) for seed in SEEDS for rate in RATES for method in METHODS]
    jobs = [job for job in jobs if not os.path.exists(
        os.path.join(study.OUT, f'{job[1]}_p{job[0]}_s{job[2]}.json'))]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 11) as pool:
        for rate, method, seed, success in pool.imap_unordered(study.run_cell, jobs):
            print(time.strftime('%H:%M'), rate, method, seed, f'{success}/200', flush=True)
    print('ALLDONE', flush=True)


if __name__ == '__main__':
    main()
