"""Study 2 tables, hypothesis tests and figures from runs_q/*.json."""

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.analyze import mcnemar_exact, plt  # noqa: E402  (shares font and style)
from omx_il.policy import collect_teleop_demos, wilson  # noqa: E402
from omx_il.quality import consistency_weights  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, 'media')
RATES = [0.0, 0.3, 0.6, 0.9]
SEEDS = [0, 1, 2]
NAMES = {
    'uniform': '균등 학습 (전부 사용)',
    'loss_filter': '손실 기준 시연 제거',
    'ours': '지지도 가중치 (제안)',
    'ours_median': '중앙값 가중치 (초기안)',
    'oracle_demo': '실수 시연 제거 (라벨 사용)',
    'oracle_harm': '실수 구간만 제외 (라벨 사용)',
    'oracle_harm_rec': '실수+회복 구간 제외 (라벨 사용)',
}
STYLE = {
    'uniform': ('#6b7280', '-', 'o'),
    'loss_filter': ('#6b21a8', '-', 's'),
    'ours': ('#e8710a', '-', 'o'),
    'ours_median': ('#f5b971', '--', 'o'),
    'oracle_demo': ('#2a6fdb', '-', 'D'),
    'oracle_harm': ('#222222', ':', '^'),
    'oracle_harm_rec': ('#9aa5b1', ':', 'v'),
}


def load():
    runs = {}
    for path in glob.glob(os.path.join(ROOT, 'runs_q', '*.json')):
        item = json.load(open(path))
        runs[(item['method'], item['rate'], item['seed'])] = item
    return runs


def pooled(runs, method, rate):
    items = [runs.get((method, rate, s)) for s in SEEDS]
    if rate == 0.0 and method not in ('uniform', 'ours'):
        items = [runs.get(('uniform', rate, s)) for s in SEEDS]
    return items if all(items) else None


def compare(runs, a, b, rate):
    ia, ib = pooled(runs, a, rate), pooled(runs, b, rate)
    oa = sum((x['outcomes'] for x in ia), [])
    ob = sum((x['outcomes'] for x in ib), [])
    return mcnemar_exact(oa, ob)


def main():
    runs = load()
    lines = ['# Study 2 결과', '',
             '| 실수 시연 비율 | 방법 | seed별 성공(/200) | 평균 | Wilson 95% (600회) | 사용 시연 | 탐지 AUROC |',
             '|---|---|---|---|---|---|---|']
    for rate in RATES:
        for method in NAMES:
            items = pooled(runs, method, rate)
            if items is None or (rate == 0.0 and method not in ('uniform', 'ours')):
                continue
            succ = [x['success'] for x in items]
            low, high = wilson(sum(succ), 600)
            auc = [x['detection_auroc'] for x in items if x['detection_auroc'] is not None]
            lines.append(f'| {int(rate * 100)}% | {NAMES[method]} | {", ".join(map(str, succ))} | '
                         f'{np.mean(succ) / 2:.1f}% | {low * 100:.1f}–{high * 100:.1f}% | '
                         f'{items[0]["demos_used"]} | {np.mean(auc):.3f} |' if auc else
                         f'| {int(rate * 100)}% | {NAMES[method]} | {", ".join(map(str, succ))} | '
                         f'{np.mean(succ) / 2:.1f}% | {low * 100:.1f}–{high * 100:.1f}% | '
                         f'{items[0]["demos_used"]} | – |')
    lines += ['', '## 가설 검정 (exact McNemar, seed 3개 합친 600쌍)', '',
              '| 가설 | 비교 | A만 성공 | B만 성공 | p |', '|---|---|---|---|---|']
    tests = [('H1', 'ours', 'uniform', 0.9), ('H2', 'ours', 'oracle_demo', 0.9),
             ('H2', 'ours', 'loss_filter', 0.9), ('H3', 'ours', 'uniform', 0.0),
             ('H4', 'oracle_harm', 'oracle_harm_rec', 0.9),
             ('추가', 'ours', 'uniform', 0.6), ('추가', 'ours', 'ours_median', 0.9),
             ('추가', 'ours', 'oracle_harm', 0.9)]
    for tag, a, b, rate in tests:
        if pooled(runs, a, rate) and pooled(runs, b, rate):
            only_a, only_b, p = compare(runs, a, b, rate)
            lines.append(f'| {tag} | {NAMES[a]} vs {NAMES[b]} (실수 {int(rate * 100)}%) | '
                         f'{only_a} | {only_b} | {p:.2g} |')
    weight_lines = ['', '## 단계별 평균 가중치 (실수 90%, seed 평균)', '',
                    '| 방법 | 정상 | 실수 | 회복 |', '|---|---|---|---|']
    for method in ('ours', 'ours_median'):
        items = pooled(runs, method, 0.9)
        if items:
            means = {k: np.mean([x['mean_weight'][k] for x in items]) for k in ('clean', 'harmful', 'recovery')}
            weight_lines.append(f'| {NAMES[method]} | {means["clean"]:.2f} | {means["harmful"]:.2f} | '
                                f'{means["recovery"]:.2f} |')
    lines += weight_lines
    with open(os.path.join(ROOT, 'study2', 'RESULTS.md'), 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    # Figure 5: success vs mistake rate.
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for method in ('oracle_harm', 'uniform', 'loss_filter', 'oracle_demo', 'ours_median', 'ours'):
        color, dash, marker = STYLE[method]
        xs, ys, lo, hi = [], [], [], []
        for rate in RATES:
            items = pooled(runs, method, rate)
            if items is None:
                continue
            succ = [x['success'] for x in items]
            low, high = wilson(sum(succ), 600)
            xs.append(rate * 100)
            ys.append(np.mean(succ) / 2)
            lo.append(low * 100)
            hi.append(high * 100)
            ax.scatter([rate * 100] * 3, np.array(succ) / 2, color=color, s=12, alpha=0.4,
                       linewidths=0, zorder=3)
        if method == 'ours':
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
        name = NAMES[method] + (' · 사후 관찰' if method == 'ours_median' else '')
        ax.plot(xs, ys, color=color, linestyle=dash, marker=marker, linewidth=2.2 if method == 'ours' else 1.6,
                markersize=7, label=name, zorder=4)
    ax.set_xticks([r * 100 for r in RATES])
    ax.set_xticklabels([f'{int(r * 100)}%' for r in RATES])
    ax.set_xlabel('실수가 섞인 시연 비율 (시연 200개 중)')
    ax.set_ylabel('성공률 (%)')
    ax.set_ylim(0, 103)
    ax.set_title('실수 시연 비율별 pick-and-place 성공률', loc='left', fontsize=13)
    ax.legend(frameon=False, fontsize=9, loc='lower left')
    ax.text(0, -0.2, '점: 학습 seed별 결과 · 띠: 제안 방법 Wilson 95% 구간 · 평가 과제 200개 고정',
            transform=ax.transAxes, fontsize=8, color='#777777')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig5_quality_vs_mistakes.png'), bbox_inches='tight')
    plt.close(fig)

    # Figure 6: weight distribution per step label on one p=0.9 demo set.
    demos = collect_teleop_demos(200, 0.9, seed=300 + RATES.index(0.9))[0]
    labels = np.concatenate([d[2] for d in demos])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    for ax, method, support in ((axes[0], 'ours_median', 0), (axes[1], 'ours', 1)):
        w = consistency_weights(demos, 8, gate=False, tau_scale=3.0, support=support)[0]
        data = [w[labels == c] for c in (0, 1, 2)]
        parts = ax.violinplot(data, showmedians=True, widths=0.8)
        for body, color in zip(parts['bodies'], ('#9aa5b1', '#c2410c', '#2a6fdb')):
            body.set_facecolor(color)
            body.set_alpha(0.55)
        for key in ('cmedians', 'cmins', 'cmaxes', 'cbars'):
            parts[key].set_color('#444444')
            parts[key].set_linewidth(1)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(['정상 구간', '실수 구간', '회복 구간'])
        ax.set_title(NAMES[method], loc='left', fontsize=11)
        ax.set_ylim(-0.02, 1.05)
    axes[0].set_ylabel('학습 가중치')
    fig.suptitle('구간 종류별 학습 가중치 분포 (실수 시연 90%, seed 0 데이터)', x=0.02, ha='left', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig6_weight_by_segment.png'), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
