"""Compare policies on five identical Cup Stacking starts."""

import argparse
import gc
import json
import os
from hashlib import sha256
from math import hypot
from pathlib import Path
from time import perf_counter

from audit_grasp import set_start
from collect_gap import OPEN_FINGER_M, STABLE_FRAMES, WRIST_CLEARANCE_M


PROJECT = Path(__file__).resolve().parent
FPS = 60
SETTLED_BLUE_Z_M = 0.9666
LIFT_ABOVE_REST_M = 0.03
LIFT_FRAMES = 12
EVAL_FILE = "eval/cup_stacking_eval.py"


def scenarios(eval_sha):
    records = []
    refs = PROJECT / "../outputs/rollout"
    for name in ("20261205-140648.jsonl", "20261205-141152.jsonl"):
        header, *episodes = [json.loads(line) for line in (refs / name).read_text(encoding="utf-8").splitlines()]
        if header["eval_sha256"] != eval_sha or len(episodes) != 3:
            raise ValueError(f"Historical rollout {name} does not match the evaluation setup.")
        records.append([(row["factors"], row["instruction"]) for row in episodes])
    if records[0] != records[1]:
        raise ValueError("The two historical rollouts did not run the same scenarios.")

    starts = [(f"original-{i}", factors, text) for i, (factors, text) in enumerate(records[0], 1)]
    supplementary = (
        ("blue-low-x-high-y", [8.862, 6.535, 1.0], [9.082, 6.456, 1.0], [4900.0, 5600.0]),
        ("high-light-low-kelvin", [8.955, 6.500, 1.0], [9.115, 6.462, 1.0], [6700.0, 4300.0]),
    )
    for name, blue, pink, light in supplementary:
        starts.append((name, {
            "object_position": {"blue_cup": blue, "pink_cup": pink},
            "lighting": {"rect_light": light},
        }, "pick up the blue cup and place it on the pink cup."))
    return starts


def public_scenarios(path, eval_sha, seed):
    header, *episodes = (json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines())
    if (header["eval_sha256"] != eval_sha or header["seed"] != seed or header["num_envs"] != 1
            or len(episodes) != 16 or [row["episode"] for row in episodes] != list(range(16))):
        raise ValueError("Expected all sixteen ordered starts from the same single-env public evaluation.")
    if any(row["status"] not in ("succeeded", "failed") for row in episodes):
        raise ValueError("The public source contains unfinished episodes.")
    return [(f"public-{i:02d}", row["factors"], row["instruction"]) for i, row in enumerate(episodes, 1)]


def custom_scenarios(path):
    from fill_eval_grid import cells_for
    from fill_v6_quotas import cups_xy
    from math import dist
    import re

    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    starts = [(row["case"], row["factors"], row["instruction"]) for row in rows]
    if not starts or len({name for name, _, _ in starts}) != len(starts):
        raise ValueError("A custom benchmark needs distinct cases.")
    for name, factors, instruction in starts:
        if (not re.fullmatch(r"[a-z0-9-]+", name) or not instruction
                or not all(cells_for(factors).values()) or dist(*cups_xy(factors)) < .11):
            raise ValueError(f"Invalid custom benchmark case: {name}.")
    return starts


def evaluate(rollout, env, obs, policy, instruction, success, max_steps, capture=None, record_closes=False):
    clock = perf_counter()
    torch = rollout.torch
    robot = env.scene["robot"]
    hand_id = robot.find_bodies("panda_hand")[0][0]
    finger_ids = robot.find_joints("panda_finger_joint.*")[0]
    blue_cup = env.scene["blue_cup"]
    pink_cup = env.scene["pink_cup"]
    closes = []
    was_closing = False
    lift_run = stable_run = max_stable = closing_steps = 0
    first_lift = first_course = first_full = None
    height_max = -float("inf")
    initial_policy_input = None

    for step in range(1, max_steps + 1):
        policy_observation = rollout.preprocess_obs_dict(obs["policy"], instruction)
        if step == 1 and capture is not None and capture.trace_only:
            raw = capture.record_initial_policy_observation(policy_observation)
            initial_policy_input = {
                "rgb_sha256": {camera: sha256(raw[camera].tobytes()).hexdigest()
                               for camera in ("front", "wrist") if camera in raw},
                "arm_joint_position_rad": robot.data.joint_pos[0, :7].tolist(),
                "finger_position_m": robot.data.joint_pos[0, finger_ids].tolist(),
            }
        capture_placement = capture is not None and capture.capture_placement_inputs and first_lift is not None
        fresh_prediction = False
        if capture_placement and policy.policy.config.type == "act":
            config = policy.policy.config
            queue = getattr(policy.policy, "_action_queue", None)
            fresh_prediction = config.temporal_ensemble_coeff is not None or (queue is not None and not queue)
        action = policy.get_action(policy_observation).to(env.device)
        if capture_placement:
            capture.record_placement_observation(step, policy_observation, action[0, 7],
                                                 fresh_prediction=fresh_prediction)
        if step == 1 and initial_policy_input is not None:
            initial_policy_input["predicted_action"] = action[0].tolist()
        if record_closes:
            # Sample the pose that existed when this action was issued.
            was_blue = blue_cup.data.root_pos_w[0]
            hand_delta = robot.data.body_pos_w[0, hand_id] - was_blue
            tcp_delta = env.scene["ee_frame"].data.target_pos_w[0, 0] - was_blue
        obs, *_ = env.step(action)
        blue = blue_cup.data.root_pos_w[0]
        pink = pink_cup.data.root_pos_w[0]
        geometry = success.func(env, **success.params)[0]
        fingers = robot.data.joint_pos[0, finger_ids]
        clearance = robot.data.body_pos_w[0, hand_id, 2] - blue[2]
        metrics = (
            blue[2:3], fingers.min().view(1), clearance.view(1), geometry.view(1),
            action[0, 7:8], blue - pink,
        )
        if record_closes:
            metrics += (hand_delta, tcp_delta)
        height, fingers_min, hand_gap, course, grip, dx, dy, dz, *close_pose = torch.cat(metrics).tolist()
        if record_closes:
            if grip < 0 and not was_closing:
                hand = [round(100 * value, 3) for value in close_pose[:3]]
                tcp = [round(100 * value, 3) for value in close_pose[3:]]
                closes.append({"step": step, "time_s": round(step / FPS, 3), "command": grip,
                               "hand_minus_blue_cm": hand, "hand_xy_cm": round(hypot(*hand[:2]), 3),
                               "tcp_minus_blue_cm": tcp, "tcp_xy_cm": round(hypot(*tcp[:2]), 3)})
            was_closing = grip < 0
        closing_steps += int(grip < 0)
        # Ignore the cup's initial drop from the spawn height onto the table.
        if step >= LIFT_FRAMES:
            height_max = max(height_max, height)
            lift_run = lift_run + 1 if height >= SETTLED_BLUE_Z_M + LIFT_ABOVE_REST_M else 0
        if lift_run >= LIFT_FRAMES and first_lift is None:
            first_lift = step
        if course and first_course is None:
            first_course = step
        stable_run = stable_run + 1 if course and fingers_min >= OPEN_FINGER_M else 0
        max_stable = max(max_stable, stable_run)
        if stable_run >= STABLE_FRAMES and hand_gap >= WRIST_CLEARANCE_M and first_full is None:
            first_full = step
        if capture is not None and step >= capture.start_step:
            tcp = env.scene["ee_frame"].data.target_pos_w[0, 0]
            joints = {}
            if capture.trace_only:
                joints = {"arm_position": robot.data.joint_pos[0, :7].tolist(),
                          "arm_target": robot.data.joint_pos_target[0, :7].tolist()}
            capture.record(step, obs["policy"], blue.tolist(), pink.tolist(),
                           robot.data.body_pos_w[0, hand_id].tolist(), fingers.tolist(), grip,
                           tcp=tcp.tolist(), hand_quat=robot.data.body_quat_w[0, hand_id].tolist(),
                           blue_quat=blue_cup.data.root_quat_w[0].tolist(),
                           pink_quat=pink_cup.data.root_quat_w[0].tolist(),
                           blue_velocity=blue_cup.data.root_lin_vel_w[0].tolist(),
                           pink_velocity=pink_cup.data.root_lin_vel_w[0].tolist(), **joints)
        if first_lift is not None and first_full is not None:
            break

    result = {
        "steps": step, "wall_s": round(perf_counter() - clock, 3),
        "lifted": first_lift is not None, "course_success": first_course is not None,
        "full_stack": first_full is not None, "first_lift_step": first_lift,
        "first_course_step": first_course, "first_full_step": first_full,
        "max_lift_above_rest_cm": round(max(0, height_max - SETTLED_BLUE_Z_M) * 100, 3),
        "max_open_stable_steps": max_stable, "closing_steps": closing_steps,
        "end_offset_cm": [round(value * 100, 3) for value in (dx, dy, dz)],
    }
    if record_closes:
        result["close_onsets"] = closes
    if initial_policy_input is not None:
        result["initial_policy_input"] = initial_policy_input
    return result


def run_benchmark(rollout, output, training_steps=1000, replay_scenario=None, run_tag=None, model_only=None,
                  replay_capture_stride=None, replay_start_step=1, replay_repeats=1, replay_trace_only=False,
                  capture_all=False, public_source=None, custom_plan=None):
    from simulator.utils.domain_randomization import randomize_light, reset_objects_apart

    args = rollout.args_cli
    eval_sha = rollout.file_sha256(EVAL_FILE)
    if public_source is not None and (model_only not in {"act", "diffusion"} or replay_scenario or custom_plan is not None):
        raise ValueError("Public strict evaluation runs all archived starts with one stock policy.")
    if custom_plan is not None:
        starts = custom_scenarios(custom_plan)
    else:
        starts = public_scenarios(public_source, eval_sha, args.seed) if public_source else scenarios(eval_sha)
    models = ("act", "diffusion")
    if model_only is not None:
        if model_only not in models:
            raise ValueError(f"Unsupported benchmark model: {model_only}")
        models = (model_only,)
    action_horizon = args.policy_action_horizon
    if replay_scenario:
        # Reproduce all earlier resets in the same order, then capture the requested ACT rollout.
        replay_index = next(i for i, item in enumerate(starts) if item[0] == replay_scenario)
        starts = starts[:replay_index + 1]
        models = ("act",)
    elif replay_repeats != 1:
        raise ValueError("Repeated capture requires a replay scenario.")
    repeats = starts + [starts[-1]] * (replay_repeats - 1)
    if run_tag:
        source = f"{run_tag}-h{action_horizon}" if action_horizon is not None else run_tag
        checkpoints = ((source, run_tag, training_steps),)
    elif training_steps == 1000:
        checkpoints = (("mixed-27", "mixed-v3", 1000), ("old-5", "first", 1000))
    else:
        checkpoints = ((f"mixed-27-{training_steps}", f"mixed-v3-{training_steps}", training_steps),)
    task = rollout.resolve_task(EVAL_FILE)
    cfg = rollout.parse_env_cfg(task, device=args.device, num_envs=1)
    cfg.use_joint_position_actions()
    cfg.seed = args.seed
    cfg.recorders = None
    success = cfg.terminations.success
    cfg.terminations.success = None
    cfg.terminations.time_out = None
    cfg.num_rerenders_on_reset = 2
    max_steps = round(FPS * cfg.episode_length_s)
    env = rollout.gym.make(task, cfg=cfg).unwrapped
    output.mkdir(parents=True, exist_ok=True)
    torch = rollout.torch
    try:
        if abs(env.step_dt * FPS - 1.0) > 1e-6:
            raise RuntimeError("The evaluation must run at 60 control steps per simulated second.")
        for _ in range(20):
            rollout.simulation_app.update()
        with torch.inference_mode(), (output / "rollouts.jsonl").open("x", encoding="utf-8") as stream:
            header = {
                "type": "header", "task": task, "eval_sha256": eval_sha,
                "seed": args.seed, "fps": FPS, "max_steps": max_steps,
                "settled_blue_z_m": SETTLED_BLUE_Z_M, "lift_m": LIFT_ABOVE_REST_M,
                "lift_frames": LIFT_FRAMES, "stable_frames": STABLE_FRAMES,
                "scenarios": [item[0] for item in starts],
                "sources": [source for source, _, _ in checkpoints],
                **({"models": list(models)} if model_only is not None else {}),
                **({"public_source": str(public_source)} if public_source else {}),
                **({"custom_plan": str(custom_plan)} if custom_plan else {}),
            }
            stream.write(json.dumps(header) + "\n")
            stream.flush()
            for model in models:
                for source, tag, updates in checkpoints:
                    model_path = PROJECT / f"outputs/train/{model}-cup-{tag}/checkpoints/{updates:06}/pretrained_model"
                    first = set_start(env, starts[0][1], reset_objects_apart, randomize_light)
                    policy = rollout.LeRobotSyncPolicy(
                        policy_type=model, pretrained_name_or_path=str(model_path),
                        camera_infos=rollout.get_camera_infos(env, first["policy"]),
                        actions_per_chunk=action_horizon, device=env.device,
                    )
                    for index, (name, factors, instruction) in enumerate(repeats):
                        obs = set_start(env, factors, reset_objects_apart, randomize_light)
                        observed = rollout.start_factors(env.scene, cfg, [0])[0]
                        for factor, assets in factors.items():
                            for asset, target in assets.items():
                                actual = observed[factor][asset]
                                if any(abs(a - b) > 1e-4 for a, b in zip(actual, target, strict=True)):
                                    raise RuntimeError(f"{name}: {asset} reset to {actual}, expected {target}")
                        policy.reset()
                        if model == "diffusion":
                            policy.diffusion_generator.manual_seed(args.seed + index)
                        print(f"[mixed benchmark] starting {model} {source} {name}", flush=True)
                        capture = None
                        capture_dir = output
                        if capture_all or name == replay_scenario:
                            from capture_mixed_replay import ReplayCapture

                            if capture_all:
                                capture_dir = output / model / name
                            elif replay_repeats > 1:
                                take = index - len(starts) + 2
                                capture_dir = output / f"take-{take:02}"
                            capture_options = {"start_step": replay_start_step, "trace_only": replay_trace_only,
                                               "capture_placement_inputs": os.environ.get("PAI_CAPTURE_PLACEMENT_INPUTS") == "1"}
                            if replay_capture_stride:
                                capture_options["stride"] = replay_capture_stride
                            capture = ReplayCapture(capture_dir / "frames", **capture_options)
                        outcome = evaluate(rollout, env, obs, policy, instruction, success, max_steps, capture,
                                           record_closes=model_only == "act")
                        record = {"type": "rollout", "model": model, "dataset": source,
                                  "training_steps": updates, "checkpoint": str(model_path.relative_to(PROJECT)),
                                  "n_action_steps": policy.policy.config.n_action_steps,
                                  "scenario": name, "factors": observed, "instruction": instruction, **outcome}
                        if capture is not None:
                            capture.finish(capture_dir / "trajectory.json")
                            if capture_dir != output:
                                (capture_dir / "rollouts.jsonl").write_text(
                                    json.dumps(header) + "\n" + json.dumps(record) + "\n", encoding="utf-8")
                        stream.write(json.dumps(record) + "\n")
                        stream.flush()
                        print("MIXED_RESULT " + json.dumps(record), flush=True)
                    del policy
                    gc.collect()
                    torch.cuda.empty_cache()
    finally:
        env.close()
        rollout.simulation_app.close()


def summarize(path, baseline=None, baseline_source="mixed-27"):
    header, *rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    models = tuple(header.get("models", ("act", "diffusion")))
    sources = tuple(header.get("sources", ("old-5", "mixed-27")))
    if baseline is not None:
        prior, *prior_rows = [json.loads(line) for line in baseline.read_text(encoding="utf-8").splitlines()]
        comparison_settings = {key: value for key, value in header.items() if key not in ("sources", "models")}
        if any(prior[key] != value for key, value in comparison_settings.items()):
            raise ValueError("The baseline and new rollout use different evaluation settings.")
        if baseline_source not in prior.get("sources", ("old-5", "mixed-27")) or baseline_source in sources:
            raise ValueError(f"Expected a distinct baseline source in {baseline}: {baseline_source}")
        rows = [row for row in prior_rows if row["dataset"] == baseline_source and row["model"] in models] + rows
        sources = (baseline_source, *sources)
    starts = header["scenarios"]
    expected = {(model, source, start) for model in models for source in sources for start in starts}
    keyed = {(row["model"], row["dataset"], row["scenario"]): row for row in rows}
    if len(rows) != len(expected) or set(keyed) != expected:
        raise ValueError("Expected one result for every model, dataset, and starting condition.")
    for start in starts:
        first = keyed[(models[0], sources[0], start)]
        for model in models:
            for source in sources:
                candidate = keyed[(model, source, start)]
                if any(candidate[key] != first[key] for key in ("factors", "instruction")):
                    raise ValueError(f"The comparison was not matched for {start}.")

    groups = {"original-three": starts[:3], "added-two": starts[3:], "all-five": starts}
    totals = []
    for model in models:
        for source in sources:
            for label, members in groups.items():
                group = [keyed[(model, source, start)] for start in members]
                totals.append({"model": model, "dataset": source, "group": label, "count": len(group),
                               **{key: sum(row[key] for row in group)
                                  for key in ("lifted", "course_success", "full_stack")}})
    return {"settings": header, "baseline": str(baseline) if baseline else None, "totals": totals, "rollouts": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize matched benchmark rollouts.")
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("--baseline", type=Path, help="Compare with a previous rollout JSONL file.")
    parser.add_argument("--baseline-source", default="mixed-27", help="Select the dataset label from the baseline.")
    args = parser.parse_args()
    result = summarize(args.rollouts, args.baseline, args.baseline_source)
    args.rollouts.with_name("summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["totals"], indent=2))
