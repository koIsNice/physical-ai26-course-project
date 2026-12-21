"""Evaluate the RGB cup policy against the same strict five benchmark starts."""

import json
from pathlib import Path

from audit_grasp import set_start
from benchmark_mixed import EVAL_FILE, FPS, evaluate, scenarios
from capture_mixed_replay import ReplayCapture
from cup_rgb_locator import CupLocator
from vision_cup_policy import VisionCupPolicy


def run(rollout, output, locator_path, random_rounds=0, *, capture_frames=False):
    from simulator.utils.domain_randomization import randomize_light, reset_objects_apart

    args = rollout.args_cli
    eval_sha = rollout.file_sha256(EVAL_FILE)
    cfg = rollout.parse_env_cfg(rollout.resolve_task(EVAL_FILE), device=args.device, num_envs=1)
    cfg.use_joint_position_actions()
    cfg.seed = args.seed
    cfg.recorders = None
    success = cfg.terminations.success
    cfg.terminations.success = cfg.terminations.time_out = None
    cfg.num_rerenders_on_reset = 2
    env = rollout.gym.make(rollout.resolve_task(EVAL_FILE), cfg=cfg).unwrapped
    locator = json.loads(locator_path.read_text(encoding="utf-8"))
    policy = VisionCupPolicy(CupLocator(locator), locator.get("wrist"), locator.get("release_gap_m"),
                             locator.get("release_z_slack_m"), locator.get("held_blue"),
                             locator.get("place_xy_bias_m", (0., 0.)), locator.get("seat_gap_m"))
    output.mkdir(parents=True, exist_ok=False)
    try:
        for _ in range(20):
            rollout.simulation_app.update()
        with rollout.torch.inference_mode(), (output / "rollouts.jsonl").open("x", encoding="utf-8") as stream:
            stream.write(json.dumps({"type": "header", "seed": args.seed, "eval_sha256": eval_sha,
                                     "locator": str(locator_path), "random_rounds": random_rounds,
                                     "fps": FPS}) + "\n")
            starts = scenarios(eval_sha) if random_rounds <= 0 else [
                (f"random-{i + 1:02}", None, "pick up the blue cup and place it on the pink cup.")
                for i in range(random_rounds)]
            for index, (name, factors, instruction) in enumerate(starts):
                if factors is None:
                    obs = env.reset(seed=args.seed + index)[0]
                else:
                    obs = set_start(env, factors, reset_objects_apart, randomize_light)
                observed = rollout.start_factors(env.scene, cfg, [0])[0]
                if factors is not None and any(
                    abs(actual - wanted) > 1e-4
                    for key, assets in factors.items()
                    for asset, values in assets.items()
                    for actual, wanted in zip(observed[key][asset], values, strict=True)
                ):
                    raise ValueError(f"Reset did not reproduce {name}: {observed}")
                policy.reset()
                print("[RGB policy] starting", name, flush=True)
                capture = ReplayCapture(output / name / "frames", trace_only=not capture_frames)
                result = evaluate(rollout, env, obs, policy, instruction, success,
                                  round(FPS * cfg.episode_length_s), capture=capture, record_closes=True)
                capture.finish(output / name / "trajectory.json")
                row = {"scenario": name, "factors": observed, "instruction": instruction,
                       **result, "events": policy.events,
                       "predicted_blue_xy": policy.blue.tolist() if policy.blue is not None else None,
                       "predicted_pink_xy": policy.pink.tolist() if policy.pink is not None else None,
                       "refinements": policy.refinements,
                       "last_phase": policy.phase, "last_palm": policy.last_palm, "last_target": policy.last_target}
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print("[RGB policy]", name, result["lifted"], result["full_stack"], policy.phase, flush=True)
    finally:
        env.close()
        rollout.simulation_app.close()
