"""Compare frozen students at selected points in a teacher-led rollout."""

import gc
import json
from pathlib import Path

import numpy as np

from audit_grasp import set_start
from benchmark_mixed import EVAL_FILE, FPS, SETTLED_BLUE_Z_M, evaluate, scenarios
from capture_mixed_replay import ReplayCapture
from cup_rgb_locator import CupLocator
from verify_v7_students import read_json, digest, same_case
from vision_cup_policy import VisionCupPolicy


ROOT = Path(__file__).resolve().parent
LOCATOR = ROOT / "outputs/vision-policy/locator-held-seated.json"
HELD_FRAMES = 12
MIN_LIFT_M = 0.12
MIN_GAP_M, MAX_GAP_M = 0.035, 0.065
MAX_RELATIVE_DRIFT_M = 0.01
SEATED_FRAMES = 6
SEATED_HEIGHT_M = (.088, .100)
SEATED_DRIFT_M = .004


class HandoffPolicy:
    def __init__(self, teacher, student, capture, *, seated=False, pregrasp=False):
        self.teacher = teacher
        self.student = student
        self.capture = capture
        self.seated = seated
        self.pregrasp = pregrasp
        self.handoff = None

    def get_action(self, obs):
        if self.handoff is not None and self.student is not None:
            return self.student.get_action(obs)

        phase = self.teacher.phase
        teacher_action = self.teacher.get_action(obs)
        transition = ("seat", "release") if self.seated else ("lift", "carry")
        if self.pregrasp:
            transition = ("descend", "close")
        if self.handoff is not None or (phase, self.teacher.phase) != transition:
            return teacher_action

        # Only previous completed steps contribute to the gate. The student
        # receives this same live observation, with no simulation reset.
        if self.pregrasp:
            row = self.capture.trajectory[-1]
            offset = np.array(row["hand"]) - np.array(row["blue"])
            gap = sum(row["fingers"])
            if (row["gripper_command"] <= 0 or gap < .072 or np.linalg.norm(offset[:2]) > .015
                    or not .070 <= offset[2] <= .110):
                raise ValueError(f"Invalid state before grasp: palm offset={offset}, finger gap={gap}")
            self.handoff = {"last_teacher_step": len(self.capture.trajectory),
                            "first_control_step": len(self.capture.trajectory) + 1,
                            "palm_minus_blue_m": offset.tolist(), "finger_gap_m": gap, "state": row}
            if self.student is None:
                return teacher_action
            self.student.reset()
            return self.student.get_action(obs)

        required = SEATED_FRAMES if self.seated else HELD_FRAMES
        rows = self.capture.trajectory[-required:]
        blue, hand, fingers = (np.array([row[key] for row in rows]) for key in ("blue", "hand", "fingers"))
        lift = blue[:, 2] - SETTLED_BLUE_Z_M
        gap = fingers.sum(axis=1)
        drift = np.linalg.norm(np.ptp(blue - hand, axis=0))
        if (len(rows) != required or np.min(gap) < MIN_GAP_M
                or np.max(gap) > MAX_GAP_M or drift > MAX_RELATIVE_DRIFT_M
                or any(row["gripper_command"] >= 0 for row in rows)):
            raise ValueError(f"Invalid held cup at {transition}: lift={lift}, gap={gap}, drift={drift}")
        if self.seated:
            pair = blue - np.array([row["pink"] for row in rows])
            seated_drift = np.linalg.norm(np.ptp(pair, axis=0))
            if (np.abs(pair[:, :2]).max() > .02 or pair[:, 2].min() < SEATED_HEIGHT_M[0]
                    or pair[:, 2].max() > SEATED_HEIGHT_M[1] or seated_drift > SEATED_DRIFT_M):
                raise ValueError(f"Teacher is outside the seated gate: relative cup pose {pair}, drift {seated_drift}")
        elif np.min(lift) < MIN_LIFT_M:
            raise ValueError(f"Teacher did not lift high enough before carry: {lift}")

        self.handoff = {"last_teacher_step": len(self.capture.trajectory),
                        "first_control_step": len(self.capture.trajectory) + 1,
                        "minimum_lift_cm": float(np.min(lift) * 100),
                        "finger_gap_mm_range": (np.array([np.min(gap), np.max(gap)]) * 1000).tolist(),
                        "max_cup_to_hand_drift_mm": float(drift * 1000),
                        "state": rows[-1]}
        if self.student is None:
            return teacher_action
        self.student.reset()
        return self.student.get_action(obs)


def run(rollout, output, *, act_comparison=False, seated=False, pregrasp=False,
        comparison_label="weighted", repeats=1):
    from simulator.utils.domain_randomization import randomize_light, reset_objects_apart

    args = rollout.args_cli
    eval_sha = rollout.file_sha256(EVAL_FILE)
    reference = read_json(ROOT / "outputs/v7-teacher/verified-results.json")
    if eval_sha != reference["stock_eval_sha256"] or args.num_envs != 1:
        raise ValueError("Expected the original course scene and one environment.")
    starts = scenarios(eval_sha)
    rollout_task = rollout.resolve_task(EVAL_FILE)
    cfg = rollout.parse_env_cfg(rollout_task, device=args.device, num_envs=1)
    cfg.use_joint_position_actions()
    cfg.seed = args.seed
    cfg.recorders = None
    success = cfg.terminations.success
    cfg.terminations.success = cfg.terminations.time_out = None
    cfg.num_rerenders_on_reset = 2
    max_steps = round(FPS * cfg.episode_length_s)
    locator = read_json(LOCATOR)
    teacher = VisionCupPolicy(CupLocator(locator), locator.get("wrist"), locator.get("release_gap_m"),
                              locator.get("release_z_slack_m"), locator.get("held_blue"),
                              locator.get("place_xy_bias_m", (0., 0.)), locator.get("seat_gap_m"))
    models = [("teacher", None, None), *[(name, name, reference["policies"][name])
                                         for name in ("act", "diffusion")]]
    if act_comparison or seated or pregrasp:
        baseline = ROOT / "outputs/train/act-cup-v7-119-light-jitter/checkpoints/028619/pretrained_model"
        expected = read_json(ROOT / "outputs/v7-light-jitter/summary.json")["training"]["weights_sha256"]["jitter"]
        jitter = ("jitter", "act", {"checkpoint": str(baseline), "weights_sha256": expected, "n_action_steps": 25})
        if seated or pregrasp:
            models = [("teacher", None, None), jitter]
        else:
            candidate = Path(args.policy_checkpoint_path).resolve()
            models = [jitter, (comparison_label, "act", {"checkpoint": str(candidate),
                                "weights_sha256": digest(candidate / "model.safetensors"), "n_action_steps": 25})]
    output.mkdir(parents=True, exist_ok=False)
    env = rollout.gym.make(rollout_task, cfg=cfg).unwrapped
    try:
        if abs(env.step_dt * FPS - 1.0) > 1e-6:
            raise ValueError("Unexpected physics step.")
        for _ in range(20):
            rollout.simulation_app.update()
        with rollout.torch.inference_mode(), (output / "rollouts.jsonl").open("x", encoding="utf-8") as log:
            header = {"type": "header", "seed": args.seed, "fps": FPS, "max_steps": max_steps,
                      "eval_sha256": eval_sha, "teacher_sha256": digest(LOCATOR),
                      "held_frames": HELD_FRAMES, "min_lift_m": MIN_LIFT_M,
                      "finger_gap_m": [MIN_GAP_M, MAX_GAP_M], "relative_drift_m": MAX_RELATIVE_DRIFT_M}
            if seated:
                header.update(handoff_stage="before_release", held_frames=SEATED_FRAMES,
                              seated_height_m=SEATED_HEIGHT_M, seated_drift_m=SEATED_DRIFT_M)
                header.pop("min_lift_m")
            if pregrasp:
                header.update(handoff_stage="before_grasp", repeats=repeats, min_open_gap_m=.072,
                              max_palm_xy_m=.015, palm_z_limits_m=[.070, .110])
                for key in ("held_frames", "min_lift_m", "finger_gap_m", "relative_drift_m"):
                    header.pop(key)
            log.write(json.dumps(header) + "\n")
            log.flush()
            for name, policy_type, specification in models:
                student = None
                if specification is not None:
                    checkpoint = ROOT / specification["checkpoint"]
                    if digest(checkpoint / "model.safetensors") != specification["weights_sha256"]:
                        raise ValueError(f"{name} checkpoint differs from the previous course evaluation.")
                    obs = set_start(env, starts[0][1], reset_objects_apart, randomize_light)
                    student = rollout.LeRobotSyncPolicy(policy_type, str(checkpoint),
                                                        rollout.get_camera_infos(env, obs["policy"]), None, env.device)
                    if student.policy.config.n_action_steps != specification["n_action_steps"]:
                        raise ValueError(f"{name} has an unexpected action horizon.")
                for index, (scenario, factors, instruction) in enumerate(starts * repeats):
                    repeat = index // len(starts) + 1
                    obs = set_start(env, factors, reset_objects_apart, randomize_light)
                    observed = rollout.start_factors(env.scene, cfg, [0])[0]
                    row = {"policy": name, "scenario": scenario, "factors": observed, "instruction": instruction}
                    if repeats > 1:
                        row["repeat"] = repeat
                    if specification:
                        row["weights_sha256"] = specification["weights_sha256"]
                    if not same_case(row, {"factors": factors, "instruction": instruction}):
                        raise ValueError(f"Reset did not reproduce {scenario}.")
                    teacher.reset()
                    if name == "diffusion":
                        student.diffusion_generator.manual_seed(args.seed + index)
                    path = output / name / (f"{scenario}-repeat-{repeat}" if repeats > 1 else scenario)
                    capture = ReplayCapture(path / "frames", trace_only=True)
                    policy = HandoffPolicy(teacher, student, capture, seated=seated, pregrasp=pregrasp)
                    print(f"[handoff] starting {name} {scenario} repeat={repeat}", flush=True)
                    outcome = evaluate(rollout, env, obs, policy, instruction, success, max_steps, capture,
                                       record_closes=pregrasp)
                    if policy.handoff is None:
                        raise ValueError(f"Teacher did not reach a valid handoff on {name} {scenario}.")
                    capture.finish(path / "trajectory.json")
                    row.update(handoff=policy.handoff, **outcome)
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    print(f"[handoff] {name} {scenario} step {policy.handoff['first_control_step']} "
                          f"course={outcome['course_success']} full={outcome['full_stack']}", flush=True)
                del policy, student
                gc.collect()
                rollout.torch.cuda.empty_cache()
    finally:
        env.close()
        rollout.simulation_app.close()
