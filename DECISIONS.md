# Decisions locked before any training

Written 2026-12-30 before the first policy was trained. Changes after this
point are appended in a dated "Amendments" section; nothing above is edited.

## Question

How does the success rate of a behaviour-cloned pick-and-place policy on an
OpenMANIPULATOR-X style arm grow with the number of demonstrations, and does
action chunking change that curve?

## Task

- Arm: joint origins and limits from ROBOTIS-GIT/open_manipulator
  (humble, `open_manipulator_x.urdf.xacro`, Apache-2.0). Capsule links.
- Cube 25 mm, drawn on radius 0.13-0.22 m, angle -50..50 deg.
  Target drawn the same way, at least 60 mm from the cube.
- Grasp: magnetic attach when the gripper is closed and the cube centre is
  within 15 mm of the grasp point. This is a simplification, not contact grasping.
- Control 20 Hz, absolute joint targets (4) + gripper command. 120 steps (6 s).

## Success (judged only at the last step)

- Cube not held, cube xy within 20 mm of the target, cube resting (z < 17.5 mm).
- Failure types: `never_grasped`, `misplaced` (grasped at some point but not
  within 20 mm at the end), `held_at_end`.

## Evaluation set

- 200 tasks from `numpy.random.default_rng(20261230)`, saved to
  `eval/eval_tasks.npy`; SHA-256 in `eval/LOCK.txt`.
- Training tasks use `default_rng(7)`; overlap with the evaluation set is checked
  and reported.
- Every policy is evaluated once on all 200 tasks. No tuning on the evaluation set.

## Conditions

- Demonstrations N in {10, 30, 100, 300}, scripted expert, successful episodes only.
- Policy A: MLP (2 x 256), one action per step.
- Policy B: same MLP predicting the next 8 actions, executed with temporal
  ensembling (exponential weights, k = 0.1).
- 3 training seeds per cell, 24 runs in total. Fixed training budget:
  20 000 gradient steps, Adam 1e-3, batch 256, inputs and outputs normalised.

## Reporting

- Success rate per cell: mean and spread over seeds, Wilson 95% interval on the
  pooled 600 trials.
- A vs B at the same N: exact McNemar per seed on the 200 paired tasks.
- Failure-type counts per cell.

## Robustness sweep (after the main grid)

- On the N = 300 models of each policy: joint-reading noise
  sigma in {0, 0.01, 0.02, 0.05} rad and observation delay in {0, 1, 2, 4} steps,
  one factor at a time, same 200 tasks, fixed noise seeds.

## Amendments

- 2026-12-30 08:59, before any result was read: the grasp point moved from
  0.105 m to 0.126 m along link5, the official `end_effector_link` offset, so
  that the cube sits between the fingertips of the official meshes. The first
  grid was stopped unread and kept in `runs_superseded_grasp105/`. The
  evaluation set is unchanged (same SHA-256). Visual meshes from the same
  repository were added with zero density; inertia is unchanged (checked by an
  expert-trajectory hash before and after).
- 2026-12-30 09:08, after reading the main grid (exploratory, labelled as such
  in every report): the single-step policy reaches within ~5 mm of the cube but
  its gripper output peaks below the 0.5 threshold, so it never closes. Two
  ablations are added to separate the causes, on the same 200 tasks, 3 seeds:
  (E1) the chunk-8 models evaluated without temporal ensembling (first action of
  each chunk only), N in {30, 100, 300}; (E2) a single-step policy whose gripper
  output is a logit trained with binary cross-entropy (joints keep MSE),
  N in {30, 100, 300}. No other setting changes.

## Amendment 3 — 2026-12-30 09:41

The user pointed out that the magnetic grasp made the cube float next to the
fingers. The grasp is now physical: slide-joint fingers (range -0.012..0.019 m,
kp 400, force limit 4 N) with friction pads (mu 1.5, condim 4); the cube is held
only by contact. 'Grasped' now means the cube rose 10 mm above the table. The
expert succeeds on 60/60 random tasks (median 52.5 steps; cube slips 2-3 mm in
the fingers while carried). All magnet-era results (Study 1 grid, robustness,
ablations, figures, videos) are moved to runs_superseded_magnet/ with the code
that produced them, and every Study 1 run is repeated unchanged on the contact
env. Tasks, eval set, policies, training and analysis are unchanged.
