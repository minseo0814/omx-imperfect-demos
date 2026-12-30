"""Comparison videos: expert vs few-demo policy vs many-demo policy on one task."""

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omx_il.env import PickPlaceEnv  # noqa: E402
from omx_il.expert import ScriptedExpert  # noqa: E402
from omx_il.policy import MlpPolicy  # noqa: E402
from omx_il.render import compose, rollout_frames  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HORIZON = {'single': 1, 'chunk8': 8}


def load_policy(name, count, seed):
    policy = MlpPolicy(HORIZON[name])
    policy.load_state_dict(torch.load(os.path.join(ROOT, 'runs', f'{name}_n{count}_s{seed}.pt')))
    return policy.eval()


def outcomes(name, count, seed):
    return json.load(open(os.path.join(ROOT, 'runs', f'{name}_n{count}_s{seed}.json')))['outcomes']


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'chunk8'
    low, high = 10, 300
    tasks = np.load(os.path.join(ROOT, 'eval', 'eval_tasks.npy'))
    few, many = outcomes(name, low, 0), outcomes(name, high, 0)
    picks = [i for i in range(len(tasks)) if few[i] != 'success' and many[i] == 'success'][:3]
    print('tasks where few fails and many succeeds:', picks, [few[i] for i in picks])
    width, height = 640, 400
    for rank, index in enumerate(picks):
        cube, target = tasks[index, :2], tasks[index, 2:]
        panels = []
        frames, result = rollout_frames(ScriptedExpert(PickPlaceEnv()), cube, target,
                                        width=width, height=height)
        panels.append((frames, '정답 시연 (expert)', f'평가 과제 #{index}', result))
        for count in (low, high):
            frames, result = rollout_frames(load_policy(name, count, 0), cube, target,
                                            width=width, height=height)
            panels.append((frames, f'학습 정책 · 시연 {count}개', 'MLP + action chunk 8'
                           if name == 'chunk8' else 'MLP 단일 action', result))
        path = os.path.join(ROOT, 'media', f'compare_{name}_task{index}.mp4')
        compose(panels, path)
        if rank == 0:
            compose(panels, os.path.join(ROOT, 'media', 'compare_hero.gif'))
        print(path, [p[3] for p in panels])


if __name__ == '__main__':
    main()
