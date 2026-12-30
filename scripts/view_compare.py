"""Watch several policies solve the same tasks side by side in one live window.

    python scripts/view_compare.py chunk8_n10_s0 chunk8_n300_s0
"""

import os
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import matplotlib  # noqa: E402
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omx_il.env import CONTROL_DT, EPISODE_STEPS, PickPlaceEnv, sample_task  # noqa: E402
from omx_il.policy import ACT_DIM  # noqa: E402
from omx_il.render import OUTCOME_TEXT, PanelRenderer, label  # noqa: E402
from scripts.view_live import load_policy  # noqa: E402


QUALITY_TITLES = {
    'oracle_demo': '실수 시연 통째로 버림 (라벨)',
    'uniform': '균등 학습 (전부 사용)',
    'ours': '지지도 가중치 (최종안)',
    'ours_median': '중앙값 가중치 (초기안)',
    'oracle_harm': '실수 구간만 제외 (라벨)',
}


def title_of(name):
    if '_p' in name:
        method, rate = name.split('_p')[0], name.split('_p')[1].split('_')[0]
        return f'{QUALITY_TITLES.get(method, method)} · 실수 {int(float(rate) * 100)}%'
    count = name.split('_n')[1].split('_')[0] if '_n' in name else '?'
    return f'시연 {count}개로 학습한 정책'


def main():
    names = sys.argv[1:] or ['chunk8_n10_s0', 'chunk8_n300_s0']
    policies = [load_policy(name) for name in names]
    envs = [PickPlaceEnv() for _ in names]
    width, height = (640, 400) if len(names) <= 2 else (520, 340)
    panels = [PanelRenderer(env, width, height) for env in envs]
    wins = [0] * len(names)
    rng = np.random.default_rng(int(time.time()))
    plt.rcParams['toolbar'] = 'None'
    fig = plt.figure(figsize=(width / 97 * len(names), height / 93))
    fig.canvas.manager.set_window_title('OMX 정책 비교 (실시간)')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')
    image = None
    episode = 0
    while plt.fignum_exists(fig.number):
        episode += 1
        cube, target = sample_task(rng)
        obs = [env.reset(cube, target) for env in envs]
        buffers = [np.full((EPISODE_STEPS + p.horizon, p.horizon, ACT_DIM), np.nan) for p in policies]
        for t in range(EPISODE_STEPS + 25):
            tick = time.time()
            if t < EPISODE_STEPS:
                for i, (policy, env) in enumerate(zip(policies, envs)):
                    with torch.no_grad():
                        chunk = policy(torch.tensor(obs[i], dtype=torch.float32)[None])[0].numpy()
                    for k in range(policy.horizon):
                        buffers[i][t + k, k] = chunk[k]
                    valid = ~np.isnan(buffers[i][t][:, 0])
                    ages = np.arange(policy.horizon)[valid]
                    weights = np.exp(-0.1 * (ages.max() - ages))
                    action = (buffers[i][t][valid] * weights[:, None]).sum(0) / weights.sum()
                    obs[i] = env.step(action)
            done = t >= EPISODE_STEPS
            if t == EPISODE_STEPS:
                for i, env in enumerate(envs):
                    wins[i] += env.outcome() == 'success'
            frames = []
            for i, (name, env, panel) in enumerate(zip(names, envs, panels)):
                outcome = env.outcome()
                frames.append(label(panel.frame(), title_of(name),
                                    f'과제 {episode} · 누적 성공 {wins[i]}/{episode if done else episode - 1}',
                                    OUTCOME_TEXT[outcome] if done else None, outcome == 'success'))
                frames.append(np.full((height, 6, 3), 255, np.uint8))
            joined = np.concatenate(frames[:-1], axis=1)
            if image is None:
                image = ax.imshow(joined)
            else:
                image.set_data(joined)
            plt.pause(max(0.001, CONTROL_DT - (time.time() - tick)))
            if not plt.fignum_exists(fig.number):
                return


if __name__ == '__main__':
    main()
