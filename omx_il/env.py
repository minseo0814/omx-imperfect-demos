"""Pick-and-place environment for an OpenMANIPULATOR-X style arm in MuJoCo.

Joint origins and limits are copied from ROBOTIS-GIT/open_manipulator
(humble branch, open_manipulator_x.urdf.xacro, Apache-2.0). Link shapes are
replaced by capsules, and grasping is simplified to a magnetic attach.
"""

import os

import numpy as np
import mujoco

MESH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets', 'omx')

CONTROL_DT = 0.05
PHYSICS_DT = 0.002
SUBSTEPS = int(round(CONTROL_DT / PHYSICS_DT))
EPISODE_STEPS = 120
CUBE_HALF = 0.0125
GRIP_OPEN = 0.010
GRIP_CLOSED = -0.012
LIFTED_Z = CUBE_HALF + 0.01
SUCCESS_XY = 0.02

JOINT_LOW = np.array([-np.pi, -1.5, -1.5, -1.7])
JOINT_HIGH = np.array([np.pi, 1.5, 1.4, 1.97])

MJCF = """
<mujoco model="omx_pick_place">
  <compiler angle="radian" meshdir="{mesh_dir}"/>
  <option timestep="{physics_dt}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><global offwidth="1920" offheight="1080"/><quality shadowsize="8192" offsamples="8"/><headlight ambient="0.32 0.32 0.32" diffuse="0.25 0.25 0.25" specular="0.05 0.05 0.05"/></visual>
  <default>
    <joint damping="0.5" armature="0.01"/>
    <geom contype="0" conaffinity="0" group="3"/>
    <default class="vis"><geom type="mesh" density="0" group="1" material="omx"/></default>
    <position kp="40" ctrlrange="-3.2 3.2"/>
    <default class="pad"><geom type="box" size="0.012 0.003 0.009" contype="1" conaffinity="1"
      condim="4" friction="1.5 0.02 0.001" solref="0.004 1" group="3"/></default>
    <default class="grip"><position kp="400" ctrlrange="-0.012 0.019" forcerange="-4 4"/></default>
  </default>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.97 0.97 0.98"
             rgb2="0.80 0.82 0.86" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.93 0.93 0.94"
             rgb2="0.89 0.89 0.90" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="12 12" reflectance="0.03"/>
    <material name="omx" rgba="0.86 0.87 0.89 1" specular="0.6" shininess="0.6"/>
    <material name="omx_dark" rgba="0.16 0.16 0.18 1" specular="0.4" shininess="0.5"/>
    <material name="cube" rgba="1.0 0.5 0.15 1" specular="0.2" shininess="0.3" emission="0.15"/>
    <mesh name="m_link1" file="link1.stl" scale="0.001 0.001 0.001"/>
    <mesh name="m_link2" file="link2.stl" scale="0.001 0.001 0.001"/>
    <mesh name="m_link3" file="link3.stl" scale="0.001 0.001 0.001"/>
    <mesh name="m_link4" file="link4.stl" scale="0.001 0.001 0.001"/>
    <mesh name="m_link5" file="link5.stl" scale="0.001 0.001 0.001"/>
    <mesh name="m_grip_l" file="gripper_left_palm.stl" scale="0.001 0.001 0.001"/>
    <mesh name="m_grip_r" file="gripper_right_palm.stl" scale="0.001 0.001 0.001"/>
  </asset>
  <worldbody>
    <light pos="0.4 -0.5 1.0" dir="-0.35 0.45 -1" diffuse="0.55 0.55 0.55" specular="0.2 0.2 0.2" castshadow="true"/>
    <light pos="-0.3 0.4 0.8" dir="0.3 -0.4 -1" diffuse="0.25 0.25 0.25" castshadow="false"/>
    <camera name="front" pos="0.55 -0.42 0.38" xyaxes="0.62 0.78 0 -0.38 0.3 0.87"/>
    <camera name="top" pos="0.17 0 0.62" xyaxes="0 -1 0 1 0 0"/>
    <geom name="table" type="plane" size="0 0 0.01" material="grid"
          contype="1" conaffinity="1" group="1"/>
    <site name="target" pos="0.18 0 0.001" size="0.02 0.001" type="cylinder"
          rgba="0.15 0.35 0.85 0.45" group="1"/>
    <body name="link1" pos="0 0 0">
      <geom type="cylinder" size="0.03 0.0085" pos="0 0 0.0085"/>
      <geom class="vis" mesh="m_link1"/>
      <body name="link2" pos="0.012 0 0.017" gravcomp="1">
        <joint name="joint1" axis="0 0 1" range="-3.1416 3.1416"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.0595" size="0.016"/>
        <geom class="vis" mesh="m_link2" pos="0 0 0.019"/>
        <body name="link3" pos="0 0 0.0595" gravcomp="1">
          <joint name="joint2" axis="0 1 0" range="-1.5 1.5"/>
          <geom type="capsule" fromto="0 0 0 0.024 0 0.128" size="0.014"/>
          <geom class="vis" mesh="m_link3"/>
          <body name="link4" pos="0.024 0 0.128" gravcomp="1">
            <joint name="joint3" axis="0 1 0" range="-1.5 1.4"/>
            <geom type="capsule" fromto="0 0 0 0.124 0 0" size="0.013"/>
            <geom class="vis" mesh="m_link4"/>
            <body name="link5" pos="0.124 0 0" gravcomp="1">
              <joint name="joint4" axis="0 1 0" range="-1.7 1.97"/>
              <geom type="capsule" fromto="0 0 0 0.07 0 0" size="0.012"/>
              <geom class="vis" mesh="m_link5"/>
              <body name="finger_l" pos="0.0817 0.021 0">
                <joint name="grip_l" type="slide" axis="0 1 0" range="-0.012 0.019" damping="2"/>
                <inertial pos="0.03 0 0" mass="0.012" diaginertia="2e-6 2e-6 2e-6"/>
                <geom class="vis" mesh="m_grip_l" material="omx_dark"/>
                <geom class="pad" pos="0.0443 0 0"/>
              </body>
              <body name="finger_r" pos="0.0817 -0.021 0">
                <joint name="grip_r" type="slide" axis="0 -1 0" range="-0.012 0.019" damping="2"/>
                <inertial pos="0.03 0 0" mass="0.012" diaginertia="2e-6 2e-6 2e-6"/>
                <geom class="vis" mesh="m_grip_r" material="omx_dark"/>
                <geom class="pad" pos="0.0443 0 0"/>
              </body>
              <site name="grasp" pos="0.126 0 0" size="0.004" rgba="1 0 0 1"/>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="cube" pos="0.18 0 {cube_half}">
      <freejoint name="cube_free"/>
      <geom type="box" size="{cube_half} {cube_half} {cube_half}" mass="0.02" group="1"
            material="cube" contype="1" conaffinity="1" condim="4" friction="1.5 0.02 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="joint1"/>
    <position joint="joint2"/>
    <position joint="joint3"/>
    <position joint="joint4"/>
    <position class="grip" joint="grip_l"/>
    <position class="grip" joint="grip_r"/>
  </actuator>
</mujoco>
""".format(physics_dt=PHYSICS_DT, cube_half=CUBE_HALF, mesh_dir=MESH_DIR)


def sample_task(rng):
    """Draw a cube position and a target position on the reachable table area."""
    def draw():
        radius = rng.uniform(0.13, 0.22)
        angle = rng.uniform(-np.deg2rad(50.0), np.deg2rad(50.0))
        return np.array([radius * np.cos(angle), radius * np.sin(angle)])

    cube = draw()
    while True:
        target = draw()
        if np.linalg.norm(target - cube) > 0.06:
            return cube, target


class PickPlaceEnv:
    """Fixed-horizon pick-and-place task with a friction (contact) grasp."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(MJCF)
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.grasp_site = self.model.site('grasp').id
        self.target_site = self.model.site('target').id
        self.cube_body = self.model.body('cube').id
        self.cube_qadr = self.model.jnt_qposadr[self.model.joint('cube_free').id]
        self.cube_vadr = self.model.jnt_dofadr[self.model.joint('cube_free').id]
        self.home = np.array([0.0, -0.6, 0.3, 0.9])
        self.target_xy = np.zeros(2)
        self.ever_attached = False
        self.gripper = 0.0
        self.step_count = 0
        self.joint_noise = 0.0
        self.obs_delay = 0
        self.history = []
        self.rng = np.random.default_rng(0)

    def reset(self, cube_xy, target_xy, joint_noise=0.0, obs_delay=0, noise_seed=0):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:4] = self.home
        self.data.ctrl[:4] = self.home
        self.data.qpos[4:6] = GRIP_OPEN
        self.data.ctrl[4:6] = GRIP_OPEN
        self.data.qpos[self.cube_qadr:self.cube_qadr + 3] = [cube_xy[0], cube_xy[1], CUBE_HALF]
        self.data.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = [1, 0, 0, 0]
        self.target_xy = np.asarray(target_xy, dtype=float)
        self.model.site_pos[self.target_site, :2] = self.target_xy
        self.ever_attached = False
        self.gripper = 0.0
        self.step_count = 0
        self.joint_noise = joint_noise
        self.obs_delay = obs_delay
        self.rng = np.random.default_rng(noise_seed)
        mujoco.mj_forward(self.model, self.data)
        self.history = []
        return self.observe()

    def cube_pos(self):
        return self.data.xpos[self.cube_body].copy()

    def grasp_pos(self):
        return self.data.site_xpos[self.grasp_site].copy()

    def _raw_obs(self):
        q = self.data.qpos[:4].copy()
        if self.joint_noise > 0.0:
            q = q + self.rng.normal(0.0, self.joint_noise, size=4)
        return np.concatenate([
            q, [self.gripper], self.grasp_pos(), self.cube_pos(),
            [self.target_xy[0], self.target_xy[1]],
        ])

    def observe(self):
        raw = self._raw_obs()
        self.history.append(raw)
        index = max(0, len(self.history) - 1 - self.obs_delay)
        return self.history[index].copy()

    def step(self, action):
        """Apply absolute joint targets (4) and a gripper command (>0.5 closes)."""
        joint_target = np.clip(action[:4], JOINT_LOW, JOINT_HIGH)
        self.data.ctrl[:4] = joint_target
        self.gripper = 1.0 if action[4] > 0.5 else 0.0
        self.data.ctrl[4:6] = GRIP_CLOSED if self.gripper > 0.5 else GRIP_OPEN
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        if self.cube_pos()[2] > LIFTED_Z:
            self.ever_attached = True
        mujoco.mj_forward(self.model, self.data)
        self.step_count += 1
        return self.observe()

    def holding(self):
        """True when the closed fingers carry the cube off the table."""
        return self.gripper > 0.5 and self.cube_pos()[2] > CUBE_HALF + 0.005

    def outcome(self):
        """Classify the final state into success or a failure type."""
        cube = self.cube_pos()
        if self.holding():
            return 'held_at_end'
        error = np.linalg.norm(cube[:2] - self.target_xy)
        if error < SUCCESS_XY and cube[2] < CUBE_HALF + 0.005:
            return 'success'
        return 'misplaced' if self.ever_attached else 'never_grasped'

    def solve_ik(self, grasp_target, q_init, iterations=60):
        """Damped least squares IK with the gripper pointing straight down."""
        data = self.ik_data
        q = np.array(q_init, dtype=float)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        down = np.array([0.0, 0.0, -1.0])
        for _ in range(iterations):
            data.qpos[:4] = q
            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_comPos(self.model, data)
            pos = data.site_xpos[self.grasp_site]
            axis = data.site_xmat[self.grasp_site].reshape(3, 3)[:, 0]
            err = np.concatenate([grasp_target - pos, 0.3 * np.cross(axis, down)])
            if np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 1e-3:
                break
            mujoco.mj_jacSite(self.model, data, jacp, jacr, self.grasp_site)
            jac = np.vstack([jacp[:, :4], 0.3 * jacr[:, :4]])
            damping = 1e-4
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), err)
            q = np.clip(q + dq, JOINT_LOW, JOINT_HIGH)
        return q
