"""Record coverage-focused, strictly successful demonstrations from the seated teacher."""

from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from collect_gap import OPEN_FINGER_M, STABLE_FRAMES, WRIST_CLEARANCE_M
from fill_eval_grid import CELLS, LIGHT, apply_profile, cell_point, cells_for, starts_from_dataset
from fill_relative_grid import candidate_profiles, pair_cell, relative_cell
from fill_v6_quotas import HELDOUT_MARGIN_M, benchmark_starts, cups_xy, max_cup_distance


ROOT = Path(__file__).resolve().parent
EVAL_FILE = "eval/cup_stacking_eval.py"


def reserved_starts():
    """Retain the five named tests and every previously evaluated teacher start."""
    starts = list(benchmark_starts().values())
    for path in sorted((ROOT / "outputs/vision-policy").glob("*/rollouts.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            row = json.loads(line)
            if "factors" in row:
                starts.append(row["factors"])
    return sorted({cups_xy(start) for start in starts})


class CoveragePlan:
    def __init__(self, base, seed):
        starts = starts_from_dataset(base)
        self.heldout = reserved_starts()
        self.pairs = Counter(map(pair_cell, starts))
        self.positions = set(map(cups_xy, starts))
        self.base_relative = Counter(map(relative_cell, starts))
        self.base_light = Counter(cells_for(start)["rect_light"] for start in starts)
        self.relative, self.lights = Counter(), Counter()
        self.pair_attempts, self.relative_attempts, self.light_attempts = Counter(), Counter(), Counter()
        self.random = np.random.default_rng(seed)
        self.candidates = []
        for cell in CELLS:
            for cost, profile in candidate_profiles(cell):
                xy = cups_xy(profile)
                if min(max_cup_distance(xy, test) for test in self.heldout) <= HELDOUT_MARGIN_M + .007:
                    continue
                key = pair_cell(profile)
                if key is not None:
                    self.candidates.append((cell, key, xy, cost, profile))

    def valid(self, start):
        return (all(cells_for(start).values()) and
                min(max_cup_distance(cups_xy(start), test) for test in self.heldout) > HELDOUT_MARGIN_M)

    def choose(self, light_cell=None, eligible=None):
        def rank(candidate):
            cell, pair, _, cost, _ = candidate
            return (self.relative[cell], self.relative_attempts[cell], self.base_relative[cell],
                    self.pairs[pair], self.pair_attempts[pair], .22 * cost + self.random.uniform(0, .18))

        cell, pair, xy, _, choice = min((item for item in self.candidates if item[2] not in self.positions
                                        and (eligible is None or eligible(item[4]))),
                                        key=rank)
        if light_cell is None:
            light_cell = min(CELLS, key=lambda c: (self.lights[c], self.light_attempts[c], self.base_light[c],
                                                   self.random.random()))
        light = cell_point("rect_light", light_cell, self.random.uniform(.18, .82, 2))
        self.positions.add(xy)
        self.pair_attempts[pair] += 1
        self.relative_attempts[cell] += 1
        self.light_attempts[light_cell] += 1
        return {**choice, LIGHT: {"rect_light": light},
                "target_cells": {**choice["target_cells"], "rect_light": light_cell}}

    def accept(self, start):
        self.pairs[pair_cell(start)] += 1
        self.relative[relative_cell(start)] += 1
        self.lights[cells_for(start)["rect_light"]] += 1


def run(gen, output, locator, base, target):
    from simulator.tasks.external import resolve_task
    from simulator.utils.domain_randomization import randomize_light, reset_objects_apart
    from simulator.utils.rollout_log import file_sha256, start_factors

    from cup_rgb_locator import CupLocator
    from vision_cup_policy import VisionCupPolicy

    args = gen.args_cli
    task = resolve_task(EVAL_FILE)
    cfg = gen.parse_env_cfg(task, device=args.device, num_envs=1)
    cfg.use_joint_position_actions()
    if os.environ.get("PAI_COLLECT_NAME_ONLY") == "1":
        cfg.reference_weights = {"name": 1.0, "color": 0.0}
    student_empty_checkpoint = os.environ.get("PAI_STUDENT_EMPTY_GRASP_HANDOFF_CHECKPOINT")
    student_empty_true_pose = os.environ.get("PAI_STUDENT_EMPTY_GRASP_TEACHER_TRUE_POSE") == "1"
    if student_empty_true_pose and not student_empty_checkpoint:
        raise ValueError("Measured cup poses are only enabled for the empty-grasp demonstration handoff.")
    verify_hotfix = os.environ.get("PAI_VERIFY_CONTROL_HOTFIX") == "1"
    if verify_hotfix and cfg.num_rerenders_on_reset != 5:
        raise RuntimeError("The course config must rerender five times after reset.")
    cfg.seed = args.seed
    stack = cfg.terminations.success
    student_deadline = round(60 * cfg.episode_length_s)
    student_checkpoint = os.environ.get("PAI_STUDENT_DESCENT_HANDOFF_CHECKPOINT")
    teacher_extra_steps = int(os.environ.get("PAI_STUDENT_DESCENT_TEACHER_EXTRA_STEPS", "0"))
    if not 0 <= teacher_extra_steps <= 600 or (teacher_extra_steps and not student_checkpoint):
        raise ValueError("Extra simulation steps are only available to the student-descent teacher, up to 600.")
    hotfix_extra_steps = int(os.environ.get("PAI_HOTFIX_COLLECTION_EXTRA_STEPS", "0"))
    if not 0 <= hotfix_extra_steps <= 360 or (hotfix_extra_steps and not verify_hotfix):
        raise ValueError("Extra recording steps require patched-environment recording, up to 360 steps.")
    max_steps = student_deadline + teacher_extra_steps + hotfix_extra_steps
    if verify_hotfix and os.environ.get("PAI_COLLECT_TABLE_RETRY") == "1":
        max_steps = 2000
    if max_steps != student_deadline:
        cfg.episode_length_s = max_steps / 60
    gen._configure_env_cfg(cfg, args, False, str(output), "teacher-v7")
    env = gen.gym.make(task, cfg=cfg).unwrapped
    gen._replace_recorder_manager(env, cfg, args)
    settings = json.loads(locator.read_text(encoding="utf-8-sig"))
    policy = VisionCupPolicy(CupLocator(settings), settings.get("wrist"), settings.get("release_gap_m"),
                             settings.get("release_z_slack_m"), settings.get("held_blue"),
                             settings.get("place_xy_bias_m", (0., 0.)), settings.get("seat_gap_m"))
    plan = CoveragePlan(base, args.seed)
    standard_release = (policy.release_gap_m, policy.seat_gap_m, policy.release_z_slack_m)
    recovery = os.environ.get("PAI_RECOVERY_COLLECTION") == "1"
    low_placement = os.environ.get("PAI_LOW_PLACEMENT_COLLECTION") == "1"
    low_replay_path = os.environ.get("PAI_LOW_PLACEMENT_REPLAY")
    low_replay = json.loads(Path(low_replay_path).read_text(encoding="utf-8-sig")) if low_replay_path else None
    if isinstance(low_replay, dict):
        low_replay = [low_replay]
    joint_replay = os.environ.get("PAI_JOINT_FILL_REPLAY")
    if joint_replay:
        from fill_joint_grid import JointGridFill

        joint_plan = JointGridFill(joint_replay)
        if not low_replay:
            raise ValueError("Joint-grid collection requires explicitly pinned starts.")
    grasp_recovery = os.environ.get("PAI_GRASP_RECOVERY_COLLECTION") == "1"
    biased_grasp = bool(low_replay) and any("first_grasp_bias_m" in profile for profile in low_replay)
    slip_recovery = biased_grasp or bool(student_empty_checkpoint)
    student = None
    if student_checkpoint or student_empty_checkpoint:
        from student_descent_collection import DescentHandoffWitness, StockActStudent

        if (not low_replay or recovery or grasp_recovery or biased_grasp
                or (student_checkpoint and student_empty_checkpoint)):
            raise ValueError("Use one student handoff behavior on separately pinned fresh starts.")
        student = StockActStudent(Path(student_checkpoint or student_empty_checkpoint).resolve(strict=True), args.device)
    empty_grasp_recovery = bool(student_empty_checkpoint) or os.environ.get("PAI_EMPTY_GRASP_RECOVERY") == "1"
    failure_event = "empty_grasp" if empty_grasp_recovery else "slip"
    if empty_grasp_recovery and not slip_recovery:
        raise ValueError("Empty grasp recovery requires pinned profiles with a first-grasp bias.")
    if slip_recovery:
        from cup_grasp_recovery import EmptyGraspRecoveryWitness, SlipRecoveryWitness

        if recovery or grasp_recovery or (biased_grasp and any("first_grasp_bias_m" not in profile for profile in low_replay)):
            raise ValueError("Slip recovery requires a separate pinned run for the standard seated teacher.")
    grasp_waypoints = os.environ.get("PAI_GRASP_RECOVERY_WAYPOINTS") == "1"
    grasp_diagonal_x = os.environ.get("PAI_GRASP_RECOVERY_DIAGONAL_X") == "1"
    single_light = os.environ.get("PAI_GRASP_SINGLE_LIGHT")
    skip_relative = os.environ.get("PAI_GRASP_SKIP_RELATIVE")
    if recovery and grasp_recovery:
        raise ValueError("Select one correction phase per collection run.")
    if recovery:
        from cup_recovery import (SEATED_PRE_RELEASE_FRAMES, NearRimHeightControl, RecoverySchedule, RecoveryWitness,
                                  low_recovery_transition, settled_seating)

        schedule = RecoverySchedule(plan, low=low_placement)
        if target != (len(low_replay) if low_replay is not None else len(schedule.cells)):
            raise ValueError("Recovery runs require one successful correction in each scheduled lighting cell.")
    elif grasp_recovery and low_replay is None:
        from cup_grasp_recovery import GraspRecoverySchedule, GraspRecoveryWitness

        cells = [tuple(map(int, single_light.split(",")))] if single_light else CELLS
        if any(cell not in CELLS for cell in cells):
            raise ValueError("Requested light cell is outside the course grid.")
        if skip_relative:
            excluded = tuple(map(int, skip_relative.split(",")))
            plan.candidates = [item for item in plan.candidates if item[0] != excluded]
        schedule = GraspRecoverySchedule(plan, target, diagonal_x=grasp_diagonal_x, cells=cells)
    elif grasp_recovery:
        from cup_grasp_recovery import GraspRecoveryWitness
    robot = env.scene["robot"]
    hand_index = robot.find_bodies("panda_hand")[0][0]
    fingers = robot.find_joints("panda_finger_joint.*")[0]
    blue_cup, pink_cup = (env.scene[f"{color}_cup"] for color in ("blue", "pink"))
    terms = [env.event_manager.get_term_cfg(name) for name in env.event_manager.active_terms["reset"]]
    if os.environ.get("PAI_COLLECT_NAME_ONLY") == "1":
        # Task construction snapshots the weights in the reset term before parse_env_cfg returns.
        reference_term, = [term for term in terms if "weights" in term.params and
                           set(term.params["weights"]) == {"name", "color"}]
        reference_term.params["weights"] = dict(cfg.reference_weights)
    exported = 0
    try:
        if abs(env.step_dt * 60 - 1) > 1e-6:
            raise ValueError("Teacher demos must be collected at 60 Hz.")
        with (output / "attempts.jsonl").open("x", encoding="utf-8") as log, gen.torch.inference_mode():
            log.write(json.dumps({"type": "header", "record": True, "seed": args.seed,
                                  "grid_source": str(base), "relative_grid": True, "target_successes": target,
                                  "eval_sha256": file_sha256(EVAL_FILE), "locator": str(locator),
                                  "placement_recovery": recovery,
                                  "low_placement": low_placement,
                                  "low_placement_replay": low_replay_path,
                                  "joint_grid_replay": joint_replay,
                                  "pinned_attempts": len(low_replay) if low_replay is not None else None,
                                  "grasp_recovery": grasp_recovery,
                                  "student_descent_checkpoint": student_checkpoint,
                                  "student_descent_student_deadline": student_deadline if student else None,
                                  "student_descent_teacher_extra_steps": teacher_extra_steps,
                                  "student_empty_grasp_checkpoint": student_empty_checkpoint,
                                  "student_empty_grasp_teacher_true_pose": student_empty_true_pose,
                                  "reset_rerenders": cfg.num_rerenders_on_reset,
                                  "collection_deadline_steps": max_steps,
                                  "slip_recovery": slip_recovery,
                                  "empty_grasp_recovery": empty_grasp_recovery,
                                  "grasp_recovery_waypoints": grasp_waypoints,
                                  "grasp_recovery_diagonal_x": grasp_diagonal_x,
                                  "grasp_single_light": single_light, "grasp_skip_relative": skip_relative,
                                  "reserved_starts": plan.heldout}) + "\n")
            log.flush()
            for attempt in range(1, args.num_demos + 1):
                profile = low_replay[attempt - 1] if low_replay is not None else (
                    schedule.choose() if recovery or grasp_recovery else plan.choose())
                apply_profile(terms, cfg, profile, reset_objects_apart, randomize_light)
                obs, _ = env.reset()
                if verify_hotfix:
                    damping = robot.root_physx_view.get_dof_dampings()
                    if damping.shape != (1, 9) or not bool((damping == 10.0).all()):
                        raise RuntimeError(f"Unexpected Franka damping after reset: {damping.tolist()}")
                    log_control_state = damping[0].tolist()
                start = start_factors(env.scene, cfg, [0])[0]
                saved_start = None
                policy.reset()
                policy.release_gap_m, policy.seat_gap_m, policy.release_z_slack_m = standard_release
                misplace = profile.get("misplace_xy_m")
                place_events = {}
                table_frames = 0
                if misplace is not None:
                    if (not verify_hotfix or not joint_replay or slip_recovery or recovery or grasp_recovery
                            or profile.get("collection_feedback") != "pick_and_seat"):
                        raise ValueError("Table retry requires a separate pinned collection.")
                    policy.release_gap_m, policy.seat_gap_m, policy.release_z_slack_m = .010, None, None
                measured_feedback = profile.get("collection_feedback")
                trial = str(profile.get("variant", "")).removeprefix("hotfix-")
                recovery_seat_feedback = bool(verify_hotfix and recovery and trial.isdigit() and int(trial) >= 3)
                policy.collection_realign_assist = recovery_seat_feedback and int(trial) >= 5
                measured_recovery_gap = None
                if measured_feedback:
                    if not joint_replay or recovery or grasp_recovery or student or measured_feedback not in ("seat", "pick_and_seat"):
                        raise ValueError("Measured feedback is only available for joint-grid teacher retries.")
                    policy.require_seated_release = True
                    seating_frames = 0
                    previous_seat_pair = None
                if measured_feedback or recovery_seat_feedback:
                    from cup_recovery import SEATED_PRE_RELEASE_FRAMES, correct_collection_seating, settled_seating
                    from vision_cup_policy import PINK_SURFACE
                student_descent = None
                if student is not None:
                    student.reset()
                if student_checkpoint:
                    student_descent = DescentHandoffWitness()
                    previous_grip = 1.0
                if "seat_descent_m_per_step" in profile:
                    rate = float(profile["seat_descent_m_per_step"])
                    if (low_replay is None or recovery or grasp_recovery or slip_recovery or policy.seat_gap_m is None
                            or not .00015 <= rate <= .00065):
                        raise ValueError("Use a pinned seated-teacher profile with a descent rate of 0.15–0.65 mm per step.")
                    policy.seat_descent_m_per_step = rate
                if slip_recovery:
                    slip = EmptyGraspRecoveryWitness() if empty_grasp_recovery else SlipRecoveryWitness()
                    slip_retry_started = False
                    first_slip_command = None
                    slip_trace = []
                if biased_grasp:
                    bias = np.asarray(profile["first_grasp_bias_m"], dtype=float)
                    if bias.shape != (3,) or not np.isfinite(bias).all():
                        raise ValueError("Use a finite 3D first-grasp bias.")
                    if empty_grasp_recovery:
                        if not .025 <= np.linalg.norm(bias[:2]) <= .1 or not 0 <= bias[2] <= .07:
                            raise ValueError("Empty grasp profiles require 25–100 mm lateral and 0–70 mm upward bias.")
                    elif not .006 <= np.linalg.norm(bias[:2]) <= .020 or not -.012 <= bias[2] <= -.004:
                        raise ValueError("Slip recovery requires 6–20 mm lateral and 4–12 mm downward bias.")
                    policy.first_grasp_bias_m = bias
                    drift = profile.get("first_grasp_drift_m")
                    if drift is not None:
                        if empty_grasp_recovery:
                            raise ValueError("The empty grasp diagnostic does not move while the fingers close.")
                        drift = np.asarray(drift, dtype=float)
                        dwell = profile["first_grasp_dwell_steps"]
                        if (drift.shape != (2,) or not np.isfinite(drift).all()
                                or not .015 <= np.linalg.norm(drift) <= .040 or not 48 <= dwell <= 72):
                            raise ValueError("Slip drift requires 15–40 mm of XY motion and 48–72 closed steps.")
                        policy.first_grasp_drift_m = drift
                        policy.first_grasp_dwell_steps = dwell
                if recovery:
                    near_rim = profile.get("near_rim_recovery", False)
                    near_seat = profile.get("near_seat_recovery", False)
                    measured_recovery_gap = profile.get("collection_measured_recovery_gap_m")
                    if measured_recovery_gap is not None and (
                        not (verify_hotfix and near_rim and recovery_seat_feedback)
                        or not .110 <= measured_recovery_gap <= .121
                    ):
                        raise ValueError("Measured recovery requires a pinned hotfix near-rim trial and 110–121 mm gap.")
                    rim_feedback = profile.get("near_rim_height_feedback", False)
                    xy_feedback = profile.get("near_rim_realign_feedback", False)
                    require_seating = profile.get("require_stable_seating", False)
                    if rim_feedback and not near_rim:
                        raise ValueError("Cup height feedback is only available for near-rim data collection.")
                    if near_seat and not rim_feedback:
                        raise ValueError("Near-seat recovery requires measured height feedback.")
                    if xy_feedback and not rim_feedback:
                        raise ValueError("Horizontal feedback requires the near-rim height controller.")
                    if require_seating and (not near_rim or policy.seat_gap_m is None):
                        raise ValueError("Stable release verification requires a near-rim seated teacher.")
                    initial_rim_bias = float(profile.get("near_rim_initial_height_bias_m", 0.))
                    if initial_rim_bias and not rim_feedback:
                        raise ValueError("An initial height compensation requires the measured height controller.")
                    height_options = {
                        "integral_gain": float(profile.get("near_rim_height_integral_gain", .07)),
                        "velocity_damping": float(profile.get("near_rim_height_velocity_damping", 0.)),
                    }
                    rim_height = (NearRimHeightControl(initial_rim_bias, near_seat=near_seat, **height_options)
                                  if rim_feedback else None)
                    raised_height = NearRimHeightControl(initial_rim_bias, **height_options) if near_seat else None
                    rim_samples = []
                    if near_rim and low_replay is None:
                        raise ValueError("Near-rim recovery requires a pinned profile.")
                    witness = RecoveryWitness(profile["recovery_direction"], low=low_placement, near_rim=near_rim,
                                              near_seat=near_seat)
                    policy.recovery_offset_m = np.asarray(profile["recovery_commanded_xy_m"])
                    if near_rim and (policy.recovery_offset_m.shape != (2,)
                                     or not np.isfinite(policy.recovery_offset_m).all()
                                     or not .020 <= np.linalg.norm(policy.recovery_offset_m) <= .045):
                        raise ValueError("Near-rim profiles require a 2–4.5 cm horizontal offset.")
                    policy.low_placement_recovery = low_placement
                    policy.near_rim_recovery = near_rim
                    policy.near_seat_recovery = near_seat
                    policy.require_seated_release = require_seating or recovery_seat_feedback
                    seating_frames = 0
                    previous_seat_pair = None
                    released_from_seat = None
                elif grasp_recovery:
                    witness = GraspRecoveryWitness(profile["grasp_direction"])
                    policy.grasp_recovery_offset_m = np.asarray(profile["grasp_commanded_xy_m"])
                    policy.grasp_recovery_waypoints = grasp_waypoints
                    policy.grasp_recovery_raise = grasp_diagonal_x and profile["grasp_direction"].endswith("X")
                started = perf_counter()
                stable = max_stable = 0
                accepted = False
                for step in range(1, max_steps + 1):
                    offset_ready = True
                    recovery_offset_seen = recovery_seat_feedback and "offset" in witness.events
                    if measured_feedback or recovery_offset_seen:
                        if step == 29 and measured_feedback == "pick_and_seat":
                            policy.begin_regrasp_demonstration(
                                obs["policy"]["joint_pos"][0].tolist(),
                                blue_cup.data.root_pos_w[0, :2].tolist(),
                                pink_cup.data.root_pos_w[0, :2].tolist(),
                            )
                        if misplace is not None and "retry" not in place_events:
                            if policy.phase in ("carry", "lower", "release", "retreat"):
                                policy.pink = np.asarray(misplace)
                            if "table" in place_events and policy.phase in ("retreat", "hold") and policy.last_palm[2] > 1.115:
                                policy.reset()
                                policy.release_gap_m, policy.seat_gap_m, policy.release_z_slack_m = standard_release
                                policy.require_seated_release = True
                                policy.begin_regrasp_demonstration(obs["policy"]["joint_pos"][0].tolist(),
                                                                   blue_cup.data.root_pos_w[0, :2].tolist(),
                                                                   pink_cup.data.root_pos_w[0, :2].tolist())
                                place_events["retry"] = step
                        elif policy.phase in ("lower", "seat") or (recovery_offset_seen and policy.phase == "recovery_realign"):
                            palm, blue, pink = (
                                np.asarray(pose.tolist()) for pose in (
                                    robot.data.body_pos_w[0, hand_index], blue_cup.data.root_pos_w[0],
                                    pink_cup.data.root_pos_w[0],
                                )
                            )
                            gap = obs["policy"]["joint_pos"][0, 7:9].sum().item()
                            if measured_recovery_gap is not None and recovery_offset_seen:
                                policy.collection_recovery_gap_m = measured_recovery_gap
                                policy.collection_cup_pair_m = blue - pink if .031 <= gap <= .070 else None
                            if .034 <= gap <= .068 and .065 <= palm[2] - blue[2] <= .110:
                                correct_collection_seating(policy, palm, blue, pink, PINK_SURFACE,
                                                           adjust_height=policy.phase != "recovery_realign")
                                if (policy.collection_realign_assist and policy.phase == "recovery_realign"
                                        and measured_recovery_gap is None
                                        and (not near_rim or blue[2] - pink[2] >= .106)):
                                    residual = blue[:2] - pink[:2]
                                    bias = policy.collection_realign_xy_bias_m - np.clip(.025 * residual, -.0005, .0005)
                                    policy.collection_realign_xy_bias_m = np.clip(bias, -.025, .025)
                            if policy.phase == "seat" and (not recovery_seat_feedback or witness.complete):
                                pair = blue - pink
                                xy_tolerance = .014 if measured_recovery_gap is not None else .010
                                settled = settled_seating(pair, previous_seat_pair, gap, xy_tolerance_m=xy_tolerance)
                                seating_frames = seating_frames + 1 if settled else 0
                                previous_seat_pair = pair
                                policy.seated_release_ready = seating_frames >= SEATED_PRE_RELEASE_FRAMES
                        else:
                            policy.collection_cup_pair_m = None
                    if biased_grasp and failure_event in slip.events and not slip_retry_started:
                        palm = np.asarray(robot.data.body_pos_w[0, hand_index].tolist())
                        gap = obs["policy"]["joint_pos"][0, 7:9].sum().item()
                        cup_xy = np.asarray(blue_cup.data.root_pos_w[0, :2].tolist())
                        if empty_grasp_recovery and measured_feedback == "pick_and_seat":
                            policy.first_grasp_bias_m = None
                            policy.begin_regrasp_demonstration(obs["policy"]["joint_pos"][0].tolist(),
                                                              cup_xy, pink_cup.data.root_pos_w[0, :2].tolist())
                        else:
                            policy.update_cup("blue", "training regrasp position", cup_xy)
                            if policy.phase != "hover" or policy.attempt == 0:
                                policy.retry(palm, gap)
                        slip_retry_started = True
                    elif student_empty_true_pose and failure_event in slip.events and not slip_retry_started:
                        policy.begin_regrasp_demonstration(obs["policy"]["joint_pos"][0].tolist(),
                                                          blue_cup.data.root_pos_w[0, :2].tolist(),
                                                          pink_cup.data.root_pos_w[0, :2].tolist())
                        slip_retry_started = True
                    if recovery and rim_height is not None:
                        height_control = None
                        if policy.phase == "recovery_offset":
                            height_control = rim_height
                        elif policy.phase == "recovery_realign" or (near_seat and policy.phase == "recovery_raise"):
                            height_control = raised_height if near_seat else rim_height
                        if height_control is not None:
                            blue_z = blue_cup.data.root_pos_w[0, 2]
                            pink_z = pink_cup.data.root_pos_w[0, 2]
                            gap = (blue_z - pink_z).item()
                            policy.rim_height_bias_m, offset_ready = height_control.update(gap)
                            if policy.collection_realign_assist and policy.phase == "recovery_realign" and near_rim:
                                policy.rim_height_bias_m += float(np.clip(.116 - gap, 0., .018))
                        if xy_feedback and not recovery_offset_seen and policy.phase == "recovery_realign":
                            residual = (blue_cup.data.root_pos_w[0, :2] - pink_cup.data.root_pos_w[0, :2]).tolist()
                            policy.rim_xy_bias_m = np.clip(policy.rim_xy_bias_m - .015 * np.asarray(residual), -.025, .025)
                    if (recovery and require_seating and policy.phase == "seat"
                            and not (recovery_seat_feedback and witness.complete)):
                        seated_pair = np.asarray((blue_cup.data.root_pos_w[0] - pink_cup.data.root_pos_w[0]).tolist())
                        seated_gap = obs["policy"]["joint_pos"][0, 7:9].sum().item()
                        seating_frames = seating_frames + 1 if settled_seating(seated_pair, previous_seat_pair, seated_gap) else 0
                        previous_seat_pair = seated_pair
                        policy.seated_release_ready = seating_frames >= SEATED_PRE_RELEASE_FRAMES
                    if student_descent is not None and student_descent.handoff is None:
                        robots = obs["policy"]["joint_pos"][0].tolist()
                        blue_position = blue_cup.data.root_pos_w[0].tolist()
                        pink_position = pink_cup.data.root_pos_w[0].tolist()
                        palm_position = robot.data.body_pos_w[0, hand_index].tolist()
                        gap = sum(robots[7:])
                        if student_descent.observe_student(step, blue_position, pink_position, palm_position, gap, previous_grip):
                            student_descent.begin_teacher(policy, robots, blue_position, pink_position, gap)
                    student_is_reaching = student_empty_checkpoint and failure_event not in slip.events
                    if student_is_reaching:
                        action = student.get_action(obs["policy"])
                    elif student_descent is not None and student_descent.handoff is None:
                        action = student.get_action(obs["policy"])
                        previous_grip = action[0, 7].item()
                    else:
                        action = policy.get_action(obs["policy"])
                    if (recovery and require_seating and policy.phase == "release"
                            and policy.seated_release_ready and released_from_seat is None):
                        released_from_seat = step
                    if low_placement and not witness.complete:
                        gap = obs["policy"]["joint_pos"][0, 7:9].sum().item()
                        pair = blue_cup.data.root_pos_w[0] - pink_cup.data.root_pos_w[0]
                        pair = np.asarray(pair.tolist())
                        if rim_height is not None and policy.phase in ("recovery_offset", "recovery_raise", "recovery_realign"):
                            rim_samples.append([step, policy.phase, *pair.tolist(), gap,
                                                policy.rim_height_bias_m, offset_ready])
                        witness.observe(step, policy.phase, pair, action[0, 7].item(), gap, offset_ready=offset_ready)
                        next_phase = low_recovery_transition(policy.phase, pair, policy.recovery_offset_m, gap, witness)
                        if next_phase is not None:
                            policy.advance(next_phase, np.asarray(policy.last_palm), gap)
                    if grasp_recovery and not witness.complete:
                        gap = obs["policy"]["joint_pos"][0, 7:9].sum().item()
                        delta = np.asarray(policy.last_palm) - blue_cup.data.root_pos_w[0].tolist()
                        witness.observe(step, delta, action[0, 7].item(), gap)
                    obs, _, _, _, _ = env.step(action)
                    if step == 6:
                        saved_start = start_factors(env.scene, cfg, [0])[0]
                        if os.environ.get("PAI_RING22") == "1":
                            from ring22 import live
                            if not live(profile, saved_start, joint_plan.reserved):
                                break
                        elif os.environ.get("PAI_RING21") == "1":
                            from ring21 import live
                            if not live(profile, saved_start, joint_plan.reserved):
                                break
                        elif os.environ.get("PAI_COLLECT_NAME_ONLY") == "1" and joint_replay and cells_for(saved_start) != cells_for(profile):
                            break
                        elif not plan.valid(saved_start) or (joint_replay and not joint_plan.permits_save(profile, saved_start)):
                            break
                    geometry = stack.func(env, **stack.params)[0]
                    blue = blue_cup.data.root_pos_w[0]
                    pink = pink_cup.data.root_pos_w[0]
                    hand_z = robot.data.body_pos_w[0, hand_index, 2]
                    opened = (robot.data.joint_pos[0, fingers] >= OPEN_FINGER_M).all()
                    if student_descent is not None and student_descent.handoff is not None and not student_descent.complete:
                        student_descent.observe_teacher(step, blue.tolist(), pink.tolist(),
                                                        robot.data.joint_pos[0, fingers].sum().item(), action[0, 7].item())
                    if slip_recovery and not slip.complete:
                        contact = gen.torch.cat((blue, action[0, 7:8], robot.data.joint_pos[0, fingers].sum().view(1)))
                        bx, by, bz, command, gap = contact.tolist()
                        slip.observe(step, [bx, by, bz], command, gap)
                        if first_slip_command is None and command < 0:
                            first_slip_command = step
                        if first_slip_command is not None and step - first_slip_command < 120:
                            slip_trace.append([step, "student" if student_is_reaching else policy.phase,
                                               command, gap, bx, by, bz])
                    state = gen.torch.stack((
                        hand_z - blue[2], geometry & opened, gen.torch.minimum(blue[2], pink[2]),
                    ))
                    if recovery and not low_placement:
                        state = gen.torch.cat((state, blue - pink, action[0, 7:8],
                                               robot.data.joint_pos[0, fingers].sum().view(1)))
                    clearance, stacked_and_open, lowest, *extras = state.tolist()
                    if misplace is not None:
                        gap = robot.data.joint_pos[0, fingers].sum().item()
                        pos = np.asarray(blue.tolist())
                        if pos[2] > 1.055 and .034 <= gap <= .068 and action[0, 7].item() < 0:
                            place_events.setdefault("second_lift" if "retry" in place_events else "lift", step)
                        if "lift" in place_events and "table" not in place_events:
                            quat = blue_cup.data.root_quat_w[0].tolist()
                            landed = (gap >= .072 and abs(pos[2] - .9666) < .008 and
                                      np.linalg.norm(pos[:2] - misplace) < .025 and
                                      np.linalg.norm(pos[:2] - pink[:2].tolist()) > .100 and
                                      1 - 2 * (quat[1]**2 + quat[2]**2) > .98)
                            table_frames = table_frames + 1 if landed else 0
                            if table_frames >= 8:
                                place_events["table"] = step
                    if recovery and not low_placement:
                        witness.observe(step, policy.phase, extras[:3], extras[3], extras[4])
                    stable = stable + 1 if stacked_and_open else 0
                    max_stable = max(max_stable, stable)
                    if stable >= STABLE_FRAMES and clearance >= WRIST_CLEARANCE_M:
                        accepted = ((not (recovery or grasp_recovery) or witness.complete)
                                    and (misplace is None or "second_lift" in place_events)
                                    and (not slip_recovery or slip.complete)
                                    and (student_descent is None or student_descent.complete))
                        break
                    if slip_recovery and failure_event not in slip.events:
                        premature_lift = slip.pre_failure_lift_frames if empty_grasp_recovery else slip.pre_slip_lift_frames
                        if policy.attempt > 0 or premature_lift >= 12:
                            break
                    if step >= 20 and lowest < .925:
                        break
                    if student_descent is not None and student_descent.handoff is None and step >= student_deadline:
                        break
                    if grasp_waypoints and policy.phase in ("grasp_offset_hover", "grasp_offset", "grasp_realign", "grasp_offset_raise", "grasp_realign_hover") and policy.elapsed >= 200:
                        break
                    phase_limit = 280 if policy.collection_realign_assist and policy.phase == "recovery_realign" else 180
                    if low_placement and policy.phase.startswith("recovery_") and policy.elapsed >= phase_limit:
                        break
                gen.auto_terminate(env, accepted)
                env.reset()
                gen.auto_terminate(env, False)
                actual = env.recorder_manager.exported_successful_episode_count
                if actual != exported + int(accepted):
                    raise RuntimeError(f"Recorder exported {actual}; expected {exported + int(accepted)}")
                exported = actual
                if accepted:
                    plan.accept(saved_start)
                    if recovery:
                        schedule.done.add(tuple(profile["target_cells"]["rect_light"]))
                    elif grasp_recovery and low_replay is None:
                        schedule.accept(profile)
                record = {"type": "attempt", "attempt": attempt, "accepted": accepted, "completed": accepted,
                          "start": start, "first_frame_factors": saved_start, "profile": profile, "steps": step,
                          "final_stable_frames": stable, "max_stable_frames": max_stable,
                          "hand_above_blue_cm": clearance * 100,
                          "last_phase": policy.phase, "duration_s": round(perf_counter() - started, 2)}
                if misplace is not None:
                    record["place_retry"] = place_events
                if verify_hotfix:
                    record["physx_joint_damping"] = log_control_state
                    record["post_recovery_seating_feedback"] = recovery_seat_feedback
                    record["collection_realign_assist"] = policy.collection_realign_assist
                if "seat_descent_m_per_step" in profile:
                    record["seating"] = {"descent_m_per_step": policy.seat_descent_m_per_step,
                                         "events": [event for event in policy.events if "seat" in (event["phase"], event["next"])]}
                if recovery:
                    record["recovery"] = {"direction": profile["recovery_direction"],
                                          "commanded_xy_m": profile["recovery_commanded_xy_m"],
                                          "carry_height_m": witness.carry_height, "near_rim": witness.near_rim,
                                          "near_seat": witness.near_seat,
                                          "near_rim_height_feedback": rim_feedback,
                                          "near_rim_realign_feedback": xy_feedback,
                                          "require_stable_seating": require_seating,
                                          "seated_release_step": released_from_seat,
                                          "seated_ready_frames": seating_frames,
                                          "last_rim_xy_bias_cm": (100 * policy.rim_xy_bias_m).tolist(),
                                          "rim_height_bias_cm": round(100 * policy.rim_height_bias_m, 3),
                                          **witness.events}
                    if low_placement:
                        record["recovery"].update(last_target=policy.last_target, last_palm=policy.last_palm,
                                                  last_witness_cup_pair_m=witness.latest_pair)
                    if measured_recovery_gap is not None:
                        record["recovery"]["measured_gap_target_m"] = measured_recovery_gap
                    if rim_feedback:
                        record["recovery"]["height_trace"] = {
                            "columns": ["step", "phase", "dx_m", "dy_m", "dz_m", "finger_gap_m",
                                        "height_bias_m", "offset_ready"],
                            "initial_bias_m": initial_rim_bias, **height_options, "rows": rim_samples}
                if grasp_recovery:
                    record["grasp_recovery"] = {"direction": profile["grasp_direction"],
                                                "commanded_xy_m": profile["grasp_commanded_xy_m"],
                                                "last_target": policy.last_target, "last_palm": policy.last_palm,
                                                **witness.events}
                if slip_recovery:
                    record["slip_recovery"] = {"first_grasp_bias_m": bias.tolist() if biased_grasp else None, **slip.events,
                                                "trace_columns": ["step", "phase", "command", "finger_gap_m",
                                                                  "blue_x_m", "blue_y_m", "blue_z_m"],
                                                "first_120_post_close_steps": slip_trace}
                if student_descent is not None:
                    record["student_descent"] = {"handoff": student_descent.handoff, "verified_descent": student_descent.descent}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(f"[teacher] attempt {attempt}: {exported}/{target} saved, {step} steps, "
                      f"last phase {policy.phase}, rel {profile['target_cells']['relative']}, "
                      f"light {profile['target_cells']['rect_light']}", flush=True)
                if (output / "stop-after-attempt").is_file():
                    print("[teacher] stopping after the completed attempt and finalizing the dataset", flush=True)
                    break
                if exported >= target:
                    break
    except Exception:
        # Kit shutdown can exit before Python reports a pending error.
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        env.recorder_manager.finalize()
        env.close()
        gen.simulation_app.close()
    if exported != target and not (verify_hotfix and low_replay is not None):
        raise RuntimeError(f"Saved {exported}/{target} demonstrations.")


if __name__ == "__main__":
    import h5py  # Load its Windows HDF5 DLL before Isaac Sim.

    generator, output, locator, base = (Path(arg).resolve() for arg in sys.argv[1:5])
    target = int(sys.argv[5])
    sys.argv = [str(generator), *sys.argv[6:]]
    spec = importlib.util.spec_from_file_location("course_generate_teacher", generator)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    run(module, output, locator, base, target)
