"""Scripted pick-and-place expert that follows Cartesian waypoints with IK."""

import numpy as np

from omx_il.env import CUBE_HALF

HOVER_Z = 0.08
GRASP_Z = CUBE_HALF
PLACE_Z = CUBE_HALF + 0.004
MAX_STEP = 0.012
REACHED = 0.004
GRIP_STEPS = 3


class ScriptedExpert:
    """Waypoint state machine; acts only from the observation, like the policy."""

    def __init__(self, env):
        self.env = env
        self.reset()

    def reset(self):
        self.phase = 0
        self.wait = 0
        self.command = None
        self.q_target = self.env.home.copy()
        self.gripper = 0.0

    def _waypoints(self, cube, target):
        return [
            ('move', np.array([cube[0], cube[1], HOVER_Z])),
            ('move', np.array([cube[0], cube[1], GRASP_Z])),
            ('grip', 1.0),
            ('move', np.array([cube[0], cube[1], HOVER_Z])),
            ('move', np.array([target[0], target[1], HOVER_Z])),
            ('move', np.array([target[0], target[1], PLACE_Z])),
            ('grip', 0.0),
            ('move', np.array([target[0], target[1], HOVER_Z])),
            ('hold', None),
        ]

    def act(self, obs, q_measured=None):
        """Return absolute joint targets (4) and a gripper command."""
        cube = obs[8:11]
        target = obs[11:13]
        if self.command is None:
            self.plan = self._waypoints(cube, target)
            self.command = obs[5:8].copy()
            if q_measured is not None:
                self.q_target = np.array(q_measured, dtype=float)
        kind, value = self.plan[self.phase]
        if kind == 'move':
            delta = value - self.command
            dist = np.linalg.norm(delta)
            if dist > MAX_STEP:
                self.command = self.command + delta / dist * MAX_STEP
            else:
                self.command = value.copy()
            self.q_target = self.env.solve_ik(self.command, self.q_target)
            grasp = obs[5:8]
            if dist <= MAX_STEP and np.linalg.norm(value - grasp) < REACHED:
                self.phase += 1
        elif kind == 'grip':
            self.gripper = value
            self.wait += 1
            if self.wait >= GRIP_STEPS:
                self.wait = 0
                self.phase += 1
        return np.concatenate([self.q_target, [self.gripper]])
