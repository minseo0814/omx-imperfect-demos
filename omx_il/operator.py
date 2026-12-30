"""Teleoperation-like demonstrator: the scripted expert plus human-style mistakes.

Every step carries a ground-truth label so a data-quality score can be checked:
0 = clean, 1 = harmful (the mistake itself), 2 = recovery (correcting the mistake).
"""

import numpy as np

from omx_il.env import CUBE_HALF
from omx_il.expert import GRIP_STEPS, HOVER_Z, MAX_STEP, REACHED, ScriptedExpert

CLEAN, HARMFUL, RECOVERY = 0, 1, 2
MISTAKES = ('hesitate', 'misaim', 'early_close')
EARLY_CLOSE_Z = CUBE_HALF + 0.03


class TeleopOperator(ScriptedExpert):
    """Scripted expert that injects the given mistakes into one episode."""

    def __init__(self, env, rng):
        self.rng = rng
        self.mistakes = ()
        super().__init__(env)

    def set_mistakes(self, mistakes):
        self.mistakes = tuple(mistakes)

    def reset(self):
        super().reset()
        self.step_count = 0
        self.pause_left = 0
        self.pause_at = -1
        self.last_action = None

    def _waypoints(self, cube, target):
        plan = [(kind, value, CLEAN) for kind, value in super()._waypoints(cube, target)]
        if 'early_close' in self.mistakes:
            low = np.array([cube[0], cube[1], EARLY_CLOSE_Z])
            plan[1:1] = [('move', low, CLEAN), ('grip', 1.0, HARMFUL), ('grip', 0.0, RECOVERY)]
        if 'misaim' in self.mistakes:
            # Aim at a wrong spot before the hover above the cube or the target, then correct.
            above_target = next(i for i, step in enumerate(plan) if step[0] == 'move'
                                and np.allclose(step[1], [target[0], target[1], HOVER_Z]))
            index = (0, above_target)[self.rng.integers(2)]
            goal = plan[index][1]
            angle = self.rng.uniform(0.0, 2.0 * np.pi)
            wrong = goal + self.rng.uniform(0.04, 0.06) * np.array([np.cos(angle), np.sin(angle), 0.0])
            plan[index:index + 1] = [('move', wrong, HARMFUL), ('move', goal, RECOVERY)]
        if 'hesitate' in self.mistakes:
            self.pause_at = int(self.rng.integers(5, 40))
            self.pause_length = int(self.rng.integers(5, 11))
        return plan

    def act(self, obs, q_measured=None):
        """Return (action, label) for the current observation."""
        cube = obs[8:11]
        target = obs[11:13]
        if self.command is None:
            self.plan = self._waypoints(cube, target)
            self.command = obs[5:8].copy()
            if q_measured is not None:
                self.q_target = np.array(q_measured, dtype=float)
        self.step_count += 1
        kind, value, label = self.plan[self.phase]
        if self.pause_at > 0 and self.step_count >= self.pause_at and kind == 'move':
            self.pause_left = self.pause_length
            self.pause_at = -1
        if self.pause_left > 0 and self.last_action is not None:
            self.pause_left -= 1
            return self.last_action.copy(), HARMFUL
        if kind == 'move':
            delta = value - self.command
            dist = np.linalg.norm(delta)
            if dist > MAX_STEP:
                self.command = self.command + delta / dist * MAX_STEP
            else:
                self.command = value.copy()
            self.q_target = self.env.solve_ik(self.command, self.q_target)
            if dist <= MAX_STEP and np.linalg.norm(value - obs[5:8]) < REACHED:
                self.phase += 1
        elif kind == 'grip':
            self.gripper = value
            self.wait += 1
            if self.wait >= GRIP_STEPS:
                self.wait = 0
                self.phase += 1
        self.last_action = np.concatenate([self.q_target, [self.gripper]])
        return self.last_action.copy(), label
