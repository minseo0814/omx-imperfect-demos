"""Tables and figures from runs/*.json."""

import glob
import json
import os
import sys
from math import comb

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omx_il.policy import wilson  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, 'media')
for path in ('/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf',
             '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'):
    if os.path.exists(path):
        font_manager.fontManager.addfont(path)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=path).get_name()
        break
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#888888', 'axes.labelcolor': '#333333',
                     'xtick.color': '#555555', 'ytick.color': '#555555',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.8,
                     'figure.dpi': 150})
COLORS = {'single': '#2a6fdb', 'chunk8': '#e8710a'}
NAMES = {'single': 'MLP 단일 action', 'chunk8': 'MLP + action chunk 8'}
FAIL_COLORS = {'never_grasped': '#9aa5b1', 'misplaced': '#c2410c', 'held_at_end': '#6b21a8'}
FAIL_NAMES = {'never_grasped': '못 집음', 'misplaced': '목표 밖에 놓음', 'held_at_end': '끝까지 들고 있음'}


def mcnemar_exact(a, b):
    """Two-sided exact McNemar on paired outcome lists (success vs not)."""
    only_a = sum(1 for x, y in zip(a, b) if x == 'success' and y != 'success')
    only_b = sum(1 for x, y in zip(a, b) if x != 'success' and y == 'success')
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return only_a, only_b, min(1.0, 2 * p)


def load():
    runs = {}
    for path in glob.glob(os.path.join(ROOT, 'runs', '*_n*_s*.json')):
        item = json.load(open(path))
        runs[(item['policy'], item['demos'], item['seed'])] = item
    return runs


def main():
    runs = load()
    counts = sorted({key[1] for key in runs})
    lines = ['| 정책 | 시연 수 | seed별 성공(/200) | 평균 성공률 | Wilson 95% (600회) |',
             '|---|---|---|---|---|']
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for name in ('single', 'chunk8'):
        means, lows, highs = [], [], []
        for count in counts:
            items = [runs[(name, count, s)] for s in (0, 1, 2) if (name, count, s) in runs]
            if not items:
                continue
            succ = [it['success'] for it in items]
            low, high = wilson(sum(succ), 200 * len(succ))
            means.append(np.mean(succ) / 2)
            lows.append(low * 100)
            highs.append(high * 100)
            ax.scatter([count] * len(succ), np.array(succ) / 2, color=COLORS[name], s=14,
                       alpha=0.45, zorder=3, linewidths=0)
            lines.append(f'| {NAMES[name]} | {count} | {", ".join(map(str, succ))} | '
                         f'{np.mean(succ) / 2:.1f}% | {low * 100:.1f}–{high * 100:.1f}% |')
        ax.fill_between(counts[:len(means)], lows, highs, color=COLORS[name], alpha=0.12, linewidth=0)
        ax.plot(counts[:len(means)], means, color=COLORS[name], linewidth=2, marker='o',
                markersize=8, label=NAMES[name], zorder=4)
        ax.annotate(f'{means[-1]:.1f}%', (counts[len(means) - 1], means[-1]),
                    textcoords='offset points', xytext=(8, -4), color='#333333', fontsize=10)
    ax.set_xscale('log')
    ax.set_xticks(counts)
    ax.set_xticklabels([str(c) for c in counts])
    ax.set_ylim(0, 100)
    ax.set_xlabel('시연 수 (개, 로그 눈금)')
    ax.set_ylabel('성공률 (%)')
    ax.set_title('시연 수별 pick-and-place 성공률', loc='left', fontsize=13, color='#111111')
    ax.legend(frameon=False, loc='upper left')
    fig.text(0.01, 0.005, '점: 학습 seed별 결과 · 띠: Wilson 95% 구간(3 seed × 200 과제) · 평가 과제 200개 고정',
             fontsize=8, color='#777777')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(FIG, 'fig1_success_vs_demos.png'))

    lines += ['', '| 시연 수 | seed | 단일만 성공 | chunk만 성공 | exact McNemar p |', '|---|---|---|---|---|']
    for count in counts:
        for seed in (0, 1, 2):
            a, b = runs.get(('single', count, seed)), runs.get(('chunk8', count, seed))
            if a and b:
                only_a, only_b, p = mcnemar_exact(a['outcomes'], b['outcomes'])
                lines.append(f'| {count} | {seed} | {only_a} | {only_b} | {p:.2g} |')

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    for ax, name in zip(axes, ('single', 'chunk8')):
        bottom = np.zeros(len(counts))
        for kind in ('never_grasped', 'misplaced', 'held_at_end'):
            vals = []
            for count in counts:
                items = [runs[(name, count, s)] for s in (0, 1, 2) if (name, count, s) in runs]
                total = sum(it['outcomes'].count(kind) for it in items)
                vals.append(100 * total / max(1, 200 * len(items)))
            xs = np.arange(len(counts))
            ax.bar(xs, vals, bottom=bottom, color=FAIL_COLORS[kind], width=0.62,
                   label=FAIL_NAMES[kind], edgecolor='white', linewidth=1.5)
            bottom += np.array(vals)
        ax.set_xticks(np.arange(len(counts)))
        ax.set_xticklabels([f'{c}개' for c in counts])
        ax.set_title(NAMES[name], loc='left', fontsize=11)
        ax.set_ylim(0, 100)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('실패 비율 (%)')
    axes[1].legend(frameon=False, loc='upper right')
    fig.suptitle('시연 수별 실패 유형 비율', x=0.01, ha='left', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig2_failure_types.png'))

    robust_path = os.path.join(ROOT, 'runs', 'robustness.json')
    if os.path.exists(robust_path):
        robust = json.load(open(robust_path))
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
        lines += ['', '| 정책 | 조건 | 수준 | seed별 성공(/200) |', '|---|---|---|---|']
        for ax, factor, xlabel, title in (
                (axes[0], 'noise', '관절 측정 잡음 σ (rad)', '관절 측정 잡음별 성공률'),
                (axes[1], 'delay', '관측 지연 (스텝, 1스텝 = 50 ms)', '관측 지연별 성공률')):
            for name in ('single', 'chunk8'):
                levels = sorted({r['level'] for r in robust if r['factor'] == factor} | {0})
                means = []
                for level in levels:
                    pool = [r for r in robust if r['policy'] == name and (
                        (r['factor'] == factor and r['level'] == level) or
                        (level == 0 and r['factor'] == 'noise' and r['level'] == 0))]
                    succ = [r['success'] for r in pool]
                    means.append(np.mean(succ) / 2)
                    lines.append(f'| {NAMES[name]} | {factor} | {level} | {", ".join(map(str, succ))} |')
                ax.plot(range(len(levels)), means, color=COLORS[name], marker='o', linewidth=2,
                        label=NAMES[name])
                ax.set_xticks(range(len(levels)))
                ax.set_xticklabels([str(lv) for lv in levels])
            ax.set_xlabel(xlabel)
            ax.set_title(title, loc='left', fontsize=11)
            ax.set_ylim(0, 100)
        axes[0].set_ylabel('성공률 (%, 시연 300개 모델)')
        axes[0].legend(frameon=False, loc='lower left')
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, 'fig3_robustness.png'))

    ablation_path = os.path.join(ROOT, 'runs', 'ablation.json')
    if os.path.exists(ablation_path):
        ablation = json.load(open(ablation_path))
        groups = [
            ('단일 action · 그리퍼 MSE', lambda c: [runs[('single', c, s)]['success'] for s in (0, 1, 2)], '#9aa5b1'),
            ('단일 action · 그리퍼 BCE (E2)', lambda c: [a['success'] for a in ablation
                                                    if a['kind'] == 'E2_single_bce' and a['demos'] == c], '#2a6fdb'),
            ('chunk 8 · ensembling 없음 (E1)', lambda c: [a['success'] for a in ablation
                                                    if a['kind'] == 'E1_chunk8_first_only' and a['demos'] == c], '#f5b77a'),
            ('chunk 8 · temporal ensembling', lambda c: [runs[('chunk8', c, s)]['success'] for s in (0, 1, 2)], '#e8710a'),
        ]
        ab_counts = [30, 100, 300]
        fig, ax = plt.subplots(figsize=(9.6, 4.4))
        width = 0.2
        lines += ['', '| 조건 (탐색적 ablation 포함) | 시연 수 | seed별 성공(/200) | 평균 |', '|---|---|---|---|']
        for g, (label, getter, color) in enumerate(groups):
            means, tops = [], []
            for c_index, count in enumerate(ab_counts):
                succ = getter(count)
                means.append(np.mean(succ) / 2)
                tops.append(max(succ) / 2)
                xs = c_index + (g - 1.5) * width
                ax.scatter([xs] * len(succ), np.array(succ) / 2, color='#333333', s=8, zorder=4)
                lines.append(f'| {label} | {count} | {", ".join(map(str, succ))} | {np.mean(succ) / 2:.1f}% |')
            bars = ax.bar(np.arange(len(ab_counts)) + (g - 1.5) * width, means, width=width * 0.92,
                          color=color, label=label, zorder=3)
            for bar, mean, top in zip(bars, means, tops):
                ax.text(bar.get_x() + bar.get_width() / 2, max(mean, top) + 2.5, f'{mean:.0f}',
                        ha='center', fontsize=8, color='#333333')
        ax.set_xticks(np.arange(len(ab_counts)))
        ax.set_xticklabels([f'시연 {c}개' for c in ab_counts])
        ax.set_ylim(0, 128)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel('성공률 (%)')
        ax.grid(axis='x', visible=False)
        ax.set_title('정책 구성 요소별 성공률', loc='left', fontsize=13)
        ax.legend(frameon=False, loc='upper left', fontsize=9, ncol=2)
        fig.text(0.01, 0.005, 'E1·E2는 본 실험 결과를 본 뒤 추가한 탐색적 ablation · 점: 학습 seed별 결과 · 평가 과제 200개 고정',
                 fontsize=8, color='#777777')
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(os.path.join(FIG, 'fig4_ablation.png'))

    with open(os.path.join(ROOT, 'RESULTS.md'), 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
