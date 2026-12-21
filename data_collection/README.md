# Demonstration collection

These are the Windows acquisition scripts used during development.
Run them from this directory. Files share imports and relative paths, so
the table groups them by function without moving modules apart.

| Stage | Entry points |
|---|---|
| Course state machine | `run.ps1 -Collect`, `collect_gap.py`, `fill_eval_grid.py` |
| Teacher | `run-v7-teacher.ps1`, `collect_v7_teacher.py`, `vision_cup_policy.py` |
| Grasp and placement corrections | `cup_grasp_recovery.py`, `cup_recovery.py` |
| Control update and verification | `prepare_control_hotfix_collection.py`, `run_control_hotfix_campaign.py`, `assemble_control_hotfix_datasets.py` |
| Targeted starts | `far_blue_experiment.py`, `near_retry.py`, `ring21.py`, `ring22.py` |
| Keyboard-assisted far-Y collection | `keyboard_tap.py`, `kb23.py`, `verify_w3_keyboard.py` |
| Release checks and merge | `audit_near_retry.py`, `audit_ring21.py`, `audit_ring22.py`, `merge_kb23.py` |

The teacher uses hand-pose feedback, damped least-squares inverse kinematics
and gripper separation to decide when to retry or lift. Selected profiles
use simulator cup measurements during recording. The final ACT receives
front and wrist RGB plus joint positions. The deployment launcher never
loads the teacher or a custom policy.

After the damping fix, 169 state-machine trajectories were retained and
166 were re-recorded. Later rounds added 24 far-blue, 84 near/retry, 128
outer-ring, 160 wider-ring and 24 far-pink trajectories. The last 24 used
the course keyboard interface, with two directed in stages and 22 driven by
telemetry. They were not human demonstrations. The v23 merge expects all
24 successful verification records. The last three pink Y bands are
[15,17), [17,19) and [19,20] cm relative to 6.48 m.

## Local prerequisites and limits

The portable Windows launchers expect PowerShell 7, a simulation environment
at `.venv/Scripts/python.exe`, local LeIsaac source and assets in `leisaac/`,
and the course IsaacLab submodule in the parent checkout. Use a path without
spaces. Review NVIDIA's license before running unattended simulation.
The scripts do not provision the simulator or download assets.

The historical campaigns also depend on local intermediate datasets, camera
calibration (`outputs/vision-policy/locator-held-seated.json`), pinned profiles
and held-out rollout logs. These machine-specific inputs and runtime outputs
are excluded. The scripts document collection logic and cannot recreate all
historical trajectories from a bare checkout. Use the published merged
dataset for training. Earlier diagnostics in this folder are independent of
the final course evaluation.
