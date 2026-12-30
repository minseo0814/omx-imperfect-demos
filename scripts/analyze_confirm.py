"""Study 3 table and hypothesis tests from runs_c/*.json."""

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.analyze import mcnemar_exact, plt  # noqa: E402
from scripts.analyze_quality import NAMES, STYLE  # noqa: E402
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
    plot_all_seeds(runs)


def plot_all_seeds(confirm_runs):
    """Draw every training seed of Study 2 and 3 as one line across the four methods."""
    runs = dict(confirm_runs)
    for path in glob.glob(os.path.join(ROOT, 'runs_q', '*.json')):
        item = json.load(open(path))
        runs[(item['method'], item['rate'], item['seed'])] = item
    labels = ['균등 학습', '지지도 가중치\n(제안)', '중앙값 가중치', '실수 구간만 제외\n(라벨 사용)']
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    for ax, rate in zip(axes, (0.6, 0.9)):
        table = np.array([[runs[(m, rate, s)]['success'] / 2 for m in METHODS] for s in range(6)])
        for row in table:
            ax.plot(range(4), row, color='#c4c9d0', linewidth=1, zorder=2)
        for index, method in enumerate(METHODS):
            color = STYLE[method][0]
            ax.scatter([index] * 6, table[:, index], color=color, s=16, alpha=0.5, linewidths=0, zorder=3)
            mean = table[:, index].mean()
            ax.scatter([index], [mean], color=color, s=70, zorder=4, edgecolors='white', linewidths=1.5)
            ax.annotate(f'{mean:.1f}%', (index, mean), textcoords='offset points', xytext=(9, -4),
                        fontsize=9, color='#333333')
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_xlim(-0.4, 3.6)
        ax.set_title(f'실수 시연 {int(rate * 100)}%', loc='left', fontsize=11)
    axes[0].set_ylabel('성공률 (%)')
    axes[0].set_ylim(58, 100)
    fig.suptitle('학습 seed별 성공률 (Study 2·3, seed 6개)', x=0.02, ha='left', fontsize=13)
    fig.text(0.02, -0.03, '선: 같은 학습 seed·같은 시연 데이터셋 · 큰 점: seed 6개 평균 · 평가 과제 200개 고정',
             fontsize=8, color='#777777')
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, 'media', 'fig7_all_seeds.png'), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
