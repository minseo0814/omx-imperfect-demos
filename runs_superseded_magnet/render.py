"""Offscreen video rendering with labelled side-by-side panels."""

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from omx_il.env import EPISODE_STEPS, PickPlaceEnv  # noqa: E402

FINGER_OPEN = 0.012
FINGER_CLOSED = -0.0055
VIEWS = {
    'front': dict(lookat=(0.11, 0.02, 0.07), distance=0.56, azimuth=215.0, elevation=-24.0),
    'side': dict(lookat=(0.15, 0.0, 0.06), distance=0.55, azimuth=270.0, elevation=-14.0),
    'top': dict(lookat=(0.16, 0.0, 0.0), distance=0.62, azimuth=180.0, elevation=-89.0),
}
FONT_PATHS = [
    '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
]


def load_font(size):
    for path in FONT_PATHS:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


class PanelRenderer:
    def __init__(self, env, width=480, height=360, camera='front'):
        self.env = env
        model = env.model
        model.site_rgba[env.grasp_site, 3] = 0.0
        self.finger_l = model.geom('finger_l').id
        self.finger_r = model.geom('finger_r').id
        self.base_l = model.geom_pos[self.finger_l].copy()
        self.base_r = model.geom_pos[self.finger_r].copy()
        self.renderer = mujoco.Renderer(model, height, width)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        view = VIEWS[camera]
        self.camera.lookat[:] = view['lookat']
        self.camera.distance = view['distance']
        self.camera.azimuth = view['azimuth']
        self.camera.elevation = view['elevation']

    def frame(self):
        env = self.env
        gap = FINGER_CLOSED if env.gripper > 0.5 else FINGER_OPEN
        env.model.geom_pos[self.finger_l] = self.base_l + [0.0, gap, 0.0]
        env.model.geom_pos[self.finger_r] = self.base_r - [0.0, gap, 0.0]
        mujoco.mj_kinematics(env.model, env.data)
        self.renderer.update_scene(env.data, camera=self.camera)
        return self.renderer.render().copy()


def label(img, title, subtitle=None, status=None, status_ok=None):
    image = Image.fromarray(img)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width, 34 if subtitle is None else 56], fill=(255, 255, 255))
    draw.text((12, 6), title, fill=(20, 20, 20), font=load_font(20))
    if subtitle:
        draw.text((12, 32), subtitle, fill=(110, 110, 110), font=load_font(15))
    if status:
        color = (30, 120, 60) if status_ok else (170, 40, 40)
        font = load_font(20)
        width = draw.textlength(status, font=font)
        draw.rectangle([image.width - width - 24, image.height - 40,
                        image.width - 8, image.height - 8], fill=(255, 255, 255))
        draw.text((image.width - width - 16, image.height - 37), status, fill=color, font=font)
    return np.array(image)


def rollout_frames(actor, cube, target, horizon=1, ensemble_k=0.1, camera='front',
                   width=480, height=360, joint_noise=0.0, obs_delay=0):
    """Run one episode with `actor` (expert object or policy) and return frames."""
    env = PickPlaceEnv()
    env.model.vis.global_.offwidth = max(width, 640)
    panel = PanelRenderer(env, width, height, camera)
    obs = env.reset(cube, target, joint_noise, obs_delay)
    frames = [panel.frame()]
    is_policy = isinstance(actor, torch.nn.Module)
    if not is_policy:
        actor.env = env
        actor.reset()
    else:
        horizon = actor.horizon
        buffer = np.full((EPISODE_STEPS + horizon, horizon, 5), np.nan)
    for t in range(EPISODE_STEPS):
        if is_policy:
            with torch.no_grad():
                chunk = actor(torch.tensor(obs, dtype=torch.float32)[None])[0].numpy()
            for i in range(horizon):
                buffer[t + i, i] = chunk[i]
            candidates = buffer[t]
            valid = ~np.isnan(candidates[:, 0])
            ages = np.arange(horizon)[valid]
            weights = np.exp(-ensemble_k * (ages.max() - ages))
            action = (candidates[valid] * weights[:, None]).sum(0) / weights.sum()
        else:
            action = actor.act(obs, env.data.qpos[:4])
        obs = env.step(action)
        frames.append(panel.frame())
    return frames, env.outcome()


OUTCOME_TEXT = {
    'success': '성공',
    'never_grasped': '실패: 못 집음',
    'misplaced': '실패: 목표 밖에 놓음',
    'held_at_end': '실패: 끝까지 들고 있음',
}


def compose(panels, path, fps=20, hold=12):
    """panels: list of (frames, title, subtitle, outcome). Writes mp4 or gif."""
    length = max(len(p[0]) for p in panels)
    out = []
    for t in range(length + hold):
        row = []
        for frames, title, subtitle, outcome in panels:
            img = frames[min(t, len(frames) - 1)]
            done = t >= len(frames) - 1
            status = OUTCOME_TEXT[outcome] if done else None
            row.append(label(img, title, subtitle, status, outcome == 'success'))
        gap = np.full((row[0].shape[0], 6, 3), 255, np.uint8)
        joined = row[0]
        for img in row[1:]:
            joined = np.concatenate([joined, gap, img], axis=1)
        out.append(joined)
    if path.endswith('.gif'):
        imageio.mimsave(path, out[::2], duration=2.0 / fps, loop=0)
    else:
        imageio.mimsave(path, out, fps=fps, quality=8, macro_block_size=2)
    return path
