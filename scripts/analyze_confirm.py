"""Study 3 table and hypothesis tests from runs_c/*.json."""

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.analyze import mcnemar_exact  # noqa: E402
from scripts.analyze_quality import NAMES  # noqa: E402
from omx_il.policy import wilson  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [3, 4, 5]
METHODS = ['uniform', 'ours', 'ours_median', 'oracle_harm']


def main():
    runs = {}
    for path in glob.glob(os.path.join(ROOT, 'runs_c', '*.json')):
        item = json.load(open(path))
        runs[(item['method'], item['rate'], item['seed'])] = item
    lines = ['# Study 3 결과 (새 seed 3·4·5)', '',
             '| 실수 시연 비율 | 방법 | seed별 성공(/200) | 평균 | Wilson 95% (600회) |', '|---|---|---|---|---|']
    for rate in (0.6, 0.9):
        for method in METHODS:
            succ = [runs[(method, rate, s)]['success'] for s in SEEDS]
            low, high = wilson(sum(succ), 600)
            lines.append(f'| {int(rate * 100)}% | {NAMES[method]} | {", ".join(map(str, succ))} | '
                         f'{np.mean(succ) / 2:.1f}% | {low * 100:.1f}–{high * 100:.1f}% |')
    lines += ['', '## 가설 검정 (exact McNemar, 600쌍)', '',
              '| 가설 | 비교 | A만 성공 | B만 성공 | p |', '|---|---|---|---|---|']
    for tag, a, b, rate in (('H5', 'ours_median', 'ours', 0.9), ('H6', 'ours_median', 'uniform', 0.9),
                            ('기술', 'ours_median', 'ours', 0.6), ('기술', 'ours_median', 'uniform', 0.6),
                            ('기술', 'ours', 'uniform', 0.9), ('기술', 'ours_median', 'oracle_harm', 0.9)):
        oa = sum((runs[(a, rate, s)]['outcomes'] for s in SEEDS), [])
        ob = sum((runs[(b, rate, s)]['outcomes'] for s in SEEDS), [])
        only_a, only_b, p = mcnemar_exact(oa, ob)
        lines.append(f'| {tag} | {NAMES[a]} vs {NAMES[b]} (실수 {int(rate * 100)}%) | {only_a} | {only_b} | {p:.2g} |')
    with open(os.path.join(ROOT, 'study3', 'RESULTS.md'), 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
