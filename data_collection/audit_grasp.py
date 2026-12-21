"""Compare learned and scripted grasps on fixed Cup Stacking starts."""

from contextlib import nullcontext
import gc
import json
from pathlib import Path
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parent
DATASET = PROJECT / "datasets/local/cup-stacking-state-machine-verified-v1"
CUPS = ("blue_cup", "pink_cup")


def load_starts():
    import pyarrow.parquet as pq

    path = PROJECT / "../outputs/rollout/20261205-140648.jsonl"
    _, first_eval, *_ = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    fields = [f"object_position.{cup}" for cup in CUPS]
    first_demo = pq.read_table(
        DATASET / "data",
        columns=["episode_index", "frame_index", "lighting.rect_light", *fields],
        filters=[("episode_index", "=", 0), ("frame_index", "=", 0)],
    ).to_pylist()[0]
    return {
        "eval-1": first_eval["factors"],
        "demo-1": {
            "object_position": {cup: first_demo[field] for cup, field in zip(CUPS, fields, strict=True)},
            "lighting": {"rect_light": first_demo["lighting.rect_light"]},
        },
    }


def set_start(env, factors, reset_objects_apart, randomize_light):
    for name in env.event_manager.active_terms["reset"]:
        term = env.event_manager.get_term_cfg(name)
        if term.func is reset_objects_apart:
            for cup in CUPS:
                base = getattr(env.cfg.scene, cup).init_state.pos
                target = factors["object_position"][cup]
                for index, axis in enumerate(("x", "y", "z")):
                    offset = target[index] - base[index]
                    term.params["pose_ranges"][cup][axis] = (offset, offset)
        if isinstance(term.func, randomize_light):
            intensity, kelvin = factors["lighting"]["rect_light"]
            term.params["intensity_range"] = (intensity, intensity)
            term.params["color_temperature_range"] = (kelvin, kelvin)
    return env.reset(seed=env.cfg.seed)[0]


def collect_trial(rollout, env, mode, output, obs, max_steps, policy=None, expert=None, damping=None):
    torch = rollout.torch
    robot = env.scene["robot"]
    hand_id = robot.find_bodies("panda_hand")[0][0]
    finger_ids = robot.find_joints("panda_finger_joint.*")[0]
    text = env.cfg.task_description
    if policy is not None:
        policy.reset()
    else:
        expert.reset()
    print(f"[audit] {mode}: {max_steps} steps", flush=True)
    ignore_override = expert is not None and damping is None
    override = (
        patch.object(robot, "write_joint_damping_to_sim", new=lambda **kwargs: None)
        if ignore_override else nullcontext()
    )
    with output.open("x", encoding="utf-8") as stream, override:
        for step in range(max_steps + 1):
            hand = robot.data.body_pos_w[0, hand_id]
            hand_rotation = robot.data.body_quat_w[0, hand_id]
            blue = env.scene["blue_cup"].data.root_pos_w[0]
            pink = env.scene["pink_cup"].data.root_pos_w[0]
            fingers = robot.data.joint_pos[0, finger_ids]
            state = torch.cat((hand, blue, pink, fingers, hand_rotation)).tolist()
            row = {"step": step, "hand": state[:3], "blue": state[3:6], "pink": state[6:9],
                   "fingers": state[9:11], "hand_rotation_wxyz": state[11:]}
            if step == max_steps or (expert is not None and expert.is_episode_done):
                stream.write(json.dumps(row) + "\n")
                break
            if policy is not None:
                action = policy.get_action(rollout.preprocess_obs_dict(obs["policy"], text)).to(env.device)
            else:
                expert.pre_step(env)
                action = expert.get_action(env)
                row["phase"] = expert._event
                expert.advance()
            action_values = action[0].tolist()
            row["action"] = action_values
            obs, *_ = env.step(action)
            row["finger_targets"] = env.action_manager.get_term("gripper_action").processed_actions[0].tolist()
            stream.write(json.dumps(row) + "\n")
    print(f"[audit] finished {mode}", flush=True)


def run_audit(rollout, output):
    from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine
    from simulator.utils.domain_randomization import randomize_light, reset_objects_apart

    torch = rollout.torch
    scenarios = load_starts()
    args = rollout.args_cli
    task = rollout.resolve_task(args.task)
    cfg = rollout.parse_env_cfg(task, device=args.device, num_envs=1)
    cfg.use_joint_position_actions()
    cfg.seed = args.seed
    cfg.recorders = None
    cfg.terminations.success = None  # Keep the final physics state for the release check.
    cfg.terminations.time_out = None
    cfg.num_rerenders_on_reset = 2
    env = rollout.gym.make(task, cfg=cfg).unwrapped
    output.mkdir(parents=True, exist_ok=False)
    metadata = {}
    try:
        for _ in range(20):
            rollout.simulation_app.update()
        with torch.inference_mode():
            robot = env.scene["robot"]
            default_damping = robot.data.joint_damping.clone()
            expert = CupStackingStateMachine()
            expert.setup(env)

            def run(mode, scenario, steps, *, controller=None, scripted=None, damping=None):
                obs = set_start(env, scenarios[scenario], reset_objects_apart, randomize_light)
                robot.write_joint_damping_to_sim(default_damping if damping is None else damping)
                key = f"{scenario}-{mode}"
                observed = rollout.start_factors(env.scene, cfg, [0])[0]
                for factor, assets in scenarios[scenario].items():
                    for asset, target in assets.items():
                        actual = observed[factor][asset]
                        if any(abs(a - b) > 1e-4 for a, b in zip(actual, target, strict=True)):
                            raise RuntimeError(f"{key}: {asset} reset to {actual}, expected {target}")
                observed["joint_damping"] = robot.data.joint_damping[0].tolist()
                metadata[key] = observed
                (output / "starts.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                collect_trial(rollout, env, key, output / f"{key}.jsonl", obs, steps, controller, scripted, damping)

            run("script-native", "eval-1", 600, scripted=expert)
            run("script-damping10", "eval-1", 600, scripted=expert, damping=10.0)
            run("script-native", "demo-1", 600, scripted=expert)
            for model in ("act", "diffusion"):
                for tag, updates in (("first", 1000), ("grasp-audit-3000", 3000)):
                    checkpoint = PROJECT / f"outputs/train/{model}-cup-{tag}/checkpoints/{updates:06}/pretrained_model"
                    obs = env.observation_manager.compute()["policy"]
                    policy = rollout.LeRobotSyncPolicy(
                        policy_type=model,
                        pretrained_name_or_path=str(checkpoint),
                        camera_infos=rollout.get_camera_infos(env, obs),
                        actions_per_chunk=None,
                        device=env.device,
                    )
                    run(f"{model}-{updates}", "eval-1", 1200 if updates == 3000 else 600, controller=policy)
                    run(f"{model}-{updates}", "demo-1", 600, controller=policy)
                    if updates == 1000:
                        run(f"{model}-1000-damping10", "eval-1", 600, controller=policy, damping=10.0)
                    del policy
                    gc.collect()
                    torch.cuda.empty_cache()
    finally:
        env.close()
        rollout.simulation_app.close()
