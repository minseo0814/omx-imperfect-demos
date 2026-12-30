"""Study 2 videos: a teleop demo with its per-step weight, and uniform vs ours."""

import json
import os
import sys

import imageio
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omx_il.env import PickPlaceEnv  # noqa: E402
from omx_il.policy import collect_teleop_demos  # noqa: E402
from scripts.view_live import load_policy  # noqa: E402
from omx_il.quality import consistency_weights, sample_demo_ids  # noqa: E402
from omx_il.render import PanelRenderer, compose, label, load_font, rollout_frames  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RATE, SEED = 0.9, 0
DEMO_SEED = 300 + 10 * SEED + 3
TITLES = (('oracle_demo', '실수 시연 통째로 버림'), ('uniform', '균등 학습'),
          ('ours', '지지도 가중치 (제안)'))
METHODS = [m for m, _ in TITLES]
SEGMENT = {0: ('정상 구간', (90, 90, 90)), 1: ('실수 구간', (194, 65, 12)),
           2: ('회복 구간', (42, 111, 219))}


def weight_overlay(img, weight, segment):
    image = Image.fromarray(img)
    draw = ImageDraw.Draw(image)
    name, color = SEGMENT[segment]
    top = image.height - 64
    draw.rectangle([0, top, image.width, image.height], fill=(255, 255, 255))
    draw.text((12, top + 6), name, fill=color, font=load_font(19))
    draw.text((140, top + 8), f'학습 가중치 w = {weight:.2f}', fill=(40, 40, 40), font=load_font(17))
    bar_left, bar_right = 12, image.width - 12
    draw.rectangle([bar_left, top + 38, bar_right, top + 52], outline=(180, 180, 180))
    draw.rectangle([bar_left, top + 38, bar_left + (bar_right - bar_left) * weight, top + 52],
                   fill=(232, 113, 10))
    return np.array(image)


def teleop_video(demos, tasks, kinds, weights):
    ids = sample_demo_ids(demos)
    pick = next(i for i, k in enumerate(kinds) if set(k) == {'misaim', 'early_close'})
    observations, actions, labels = demos[pick]
    w = weights[ids == pick]
    env = PickPlaceEnv()
    panel = PanelRenderer(env, 800, 500)
    env.reset(tasks[pick][:2], tasks[pick][2:])
    frames = []
    for t, action in enumerate(actions):
        img = label(panel.frame(), '원격조작 시연 (실수 포함)',
                    '엉뚱한 곳 겨냥 → 바로잡기 · 너무 일찍 집기 → 다시 열기')
        frames.append(weight_overlay(img, float(w[t]), int(labels[t])))
        env.step(action)
    frames += [frames[-1]] * 15
    path = os.path.join(ROOT, 'media', 'teleop_weights.mp4')
    imageio.mimsave(path, frames, fps=20, quality=8, macro_block_size=2)
    imageio.mimsave(os.path.join(ROOT, 'media', 'teleop_weights.gif'),
                    [f[::2, ::2] for f in frames[::2]], duration=0.1, loop=0)
    print(path, 'demo', pick, kinds[pick], 'env outcome', env.outcome())


def main():
    demos, flags, tasks, kinds, _ = collect_teleop_demos(200, RATE, seed=DEMO_SEED)
    weights = consistency_weights(demos, 8, gate=False, tau_scale=3.0, support=1)[0]
    teleop_video(demos, tasks, kinds, weights)
    logged = {m: json.load(open(os.path.join(ROOT, 'runs_q', f'{m}_p{RATE}_s{SEED}.json')))['outcomes']
              for m in METHODS}
    models = {m: load_policy(f'{m}_p{RATE}_s{SEED}') for m in METHODS}
    eval_tasks = np.load(os.path.join(ROOT, 'eval', 'eval_tasks.npy'))
    picks = [i for i in range(200) if logged['oracle_demo'][i] != 'success'
             and logged['uniform'][i] != 'success' and logged['ours'][i] == 'success'][:3]
    print('tasks where dropping demos and uniform fail, ours succeeds:', picks)
    for rank, index in enumerate(picks):
        cube, target = eval_tasks[index, :2], eval_tasks[index, 2:]
        panels = []
        for method, title in TITLES:
            frames, result = rollout_frames(models[method], cube, target, width=560, height=380)
            match = result == logged[method][index]
            print(index, method, result, 'matches log' if match else f'MISMATCH log={logged[method][index]}')
            panels.append((frames, title, f'실수 시연 90% · 평가 과제 #{index}', result))
        compose(panels, os.path.join(ROOT, 'media', f'quality_task{index}.mp4'))
        if rank == 0:
            compose(panels, os.path.join(ROOT, 'media', 'quality_hero.gif'))


if __name__ == '__main__':
    main()
