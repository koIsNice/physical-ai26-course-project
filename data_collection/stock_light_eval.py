"""Run the course evaluator with pinned resets and passive physics traces."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parent
SWEEP_CASE = "original-3"


def install_strict_release(env, torch):
    from benchmark_mixed import LIFT_ABOVE_REST_M, LIFT_FRAMES, SETTLED_BLUE_Z_M
    from collect_gap import OPEN_FINGER_M, STABLE_FRAMES, WRIST_CLEARANCE_M

    term = env.termination_manager.get_term_cfg("success")
    course_geometry = term.func
    robot = env.scene["robot"]
    blue = env.scene["blue_cup"]
    finger_ids = robot.find_joints("panda_finger_joint.*")[0]
    hand_id = robot.find_bodies("panda_hand")[0][0]
    consecutive = torch.zeros_like(env.episode_length_buf)
    consecutive_lift = torch.zeros_like(consecutive)
    lifted = torch.zeros_like(consecutive, dtype=torch.bool)

    def complete(current_env, **params):
        geometry = course_geometry(current_env, **params)
        fingers_open = (robot.data.joint_pos[:, finger_ids] >= OPEN_FINGER_M).all(dim=1)
        height = blue.data.root_pos_w[:, 2]
        clearance = robot.data.body_pos_w[:, hand_id, 2] - height
        step = current_env.episode_length_buf
        lifted.logical_and_(step != 1)
        valid_height = (step >= LIFT_FRAMES) & (height >= SETTLED_BLUE_Z_M + LIFT_ABOVE_REST_M)
        consecutive_lift.copy_(torch.where(valid_height, consecutive_lift + 1, 0))
        lifted.logical_or_(consecutive_lift >= LIFT_FRAMES)
        consecutive.copy_(torch.where(step == 1, 0, consecutive))
        consecutive.copy_(torch.where(geometry & fingers_open, consecutive + 1, 0))
        return lifted & (consecutive >= STABLE_FRAMES) & (clearance >= WRIST_CLEARANCE_M)

    term.func = complete
    env.termination_manager.set_term_cfg("success", term)
    return hand_id


def case_plan():
    from verify_v7_students import fixed_cases

    fixed = fixed_cases()
    sweep = deepcopy(fixed[SWEEP_CASE])
    for intensity_name, intensity in (("low", 3200), ("high", 7200)):
        for temperature_name, temperature in (("warm", 3300), ("cool", 6200)):
            name = f"{intensity_name}-{temperature_name}"
            row = deepcopy(sweep)
            row["factors"]["lighting"]["rect_light"] = [intensity, temperature]
            fixed[name] = row
    return fixed


class RolloutTrace:
    def __init__(self, env, cfg, directory, plan, capture_cases, *, pin_resets=True, strict_release=False,
                 initial_motion=None, recorded_replay=False):
        import numpy as np
        import torch
        from capture_mixed_replay import ReplayCapture, save_camera_pair
        from fill_eval_grid import apply_profile
        from simulator import FRANKA_JOINT_NAMES
        from simulator.utils.domain_randomization import randomize_light, reset_objects_apart
        from simulator.utils.rollout_log import start_factors
        from verify_v7_students import same_case

        if env.num_envs != 1 or abs(env.step_dt * 60 - 1.0) > 1e-6:
            raise ValueError("Expected one simulator at 60 Hz for the original evaluator.")
        self.env = env
        self.directory = directory
        self.plan = iter(plan.items())
        self.torch = torch
        self.robot = env.scene["robot"]
        self.blue = env.scene["blue_cup"]
        self.pink = env.scene["pink_cup"]
        self.tcp = env.scene["ee_frame"]
        self.fingers = self.robot.find_joints("panda_finger_joint.*")[0]
        self.strict_hand = install_strict_release(env, torch) if strict_release else None
        self.arm = self.robot.find_joints(FRANKA_JOINT_NAMES[:7], preserve_order=True)[0] if strict_release else None
        self.case = None
        self.action = None
        self.trial = None
        override_commands = None
        if initial_motion is not None:
            override_commands = np.asarray(initial_motion["fixed_motion_commands"], dtype=np.float32)
            expected_state = np.asarray(initial_motion["reset_joint_positions"], dtype=np.float32)
            if (override_commands.shape != (25, 8) or expected_state.shape != (9,)
                    or not np.isfinite(override_commands).all() or not (override_commands[:, 7] >= 0).all()):
                raise ValueError("Expected 25 finite open-gripper commands for this startup diagnostic.")
        reset = env.reset
        step = env.step
        termination = env.termination_manager.compute
        terms = [env.event_manager.get_term_cfg(name) for name in env.event_manager.active_terms["reset"]]

        def reset_case(*args, **kwargs):
            if self.trial is not None:
                raise RuntimeError(f"Rollout reset before the last episode finished: {self.case}.")
            self.case, row = next(self.plan)
            if pin_resets:
                apply_profile(terms, cfg, row["factors"], reset_objects_apart, randomize_light)
                cfg.task_text = env.cfg.task_text = lambda _env, _index: row["instruction"]
            result = reset(*args, **kwargs)
            self.trial = {"scenario": self.case, "initial": self.physics(), "steps": [],
                          "reset_rerenders": cfg.num_rerenders_on_reset}
            if not pin_resets:
                observed = {"factors": start_factors(env.scene, cfg, [0])[0], "instruction": cfg.task_text(env, 0)}
                if not same_case(observed, row):
                    raise RuntimeError(f"Natural public reset does not match the official archive for {self.case}.")
                self.trial.update(observed)
                self.trial["stock_archive_status"] = row["status"]
                raw = ReplayCapture._copy_policy_observation(result[0]["policy"])
                if set(raw) != {"front", "wrist", "joint_pos"}:
                    raise RuntimeError("Missing ACT input in the native reset observation.")
                np.savez(directory / f"{self.case}-initial.npz", **raw)
                self.trial["initial_rgb_sha256"] = {camera: sha256(raw[camera].tobytes()).hexdigest()
                                                    for camera in ("front", "wrist")}
                if override_commands is not None:
                    if not np.array_equal(raw["joint_pos"], expected_state):
                        raise RuntimeError(f"The initial robot state differs from the recorded startup plan for {self.case}.")
                    self.trial["startup_override_steps"] = 0
                    self.trial["startup_override_commands_sha256"] = sha256(override_commands.tobytes()).hexdigest()
            if recorded_replay:
                observed = {"factors": start_factors(env.scene, cfg, [0])[0], "instruction": cfg.task_text(env, 0)}
                if not same_case(observed, row):
                    raise RuntimeError("The replay reset differs from the recorded opening.")
                self.trial.update(observed)
                self.trial["source_steps"] = len(row["steps"])
            if self.case in capture_cases:
                (directory / self.case / "frames").mkdir(parents=True, exist_ok=False)
                if recorded_replay:
                    save_camera_pair(result[0]["policy"], directory / self.case / "frames/00000.png")
            print(f"[light comparison] starting {self.case}", flush=True)
            return result

        def tracked_step(action):
            step_index = len(self.trial["steps"])
            if not pin_resets and step_index == 0:
                self.trial["first_predicted_action"] = action[0].tolist()
            if override_commands is not None and step_index < len(override_commands):
                action = torch.as_tensor(override_commands[step_index:step_index + 1], device=action.device, dtype=action.dtype)
                self.trial["startup_override_steps"] += 1
            self.action = action
            try:
                result = step(action)
                if self.case in capture_cases and self.trial is not None:
                    frame = len(self.trial["steps"])
                    if frame % 6 == 0:
                        save_camera_pair(result[0]["policy"], directory / self.case / "frames" / f"{frame:05}.png")
                return result
            finally:
                self.action = None

        def observe_termination():
            done = termination()
            if self.trial is None or self.action is None:
                raise RuntimeError("Unexpected termination hook outside a rollout step.")
            self.trial["steps"].append(self.physics())
            if bool(done[0]):
                self.trial["success"] = bool(env.termination_manager.terminated[0])
                path = directory / f"{self.case}.json"
                with path.open("x", encoding="utf-8") as stream:
                    json.dump(self.trial, stream, separators=(",", ":"))
                self.trial = None
            return done

        env.reset = reset_case
        env.step = tracked_step
        env.termination_manager.compute = observe_termination

    def physics(self):
        values = [self.blue.data.root_pos_w[0], self.pink.data.root_pos_w[0],
                  self.tcp.data.target_pos_w[0, 0], self.robot.data.joint_pos[0, self.fingers]]
        if self.action is not None:
            values.append(self.action[0, 7:8])
        if self.strict_hand is not None:
            values.extend((self.robot.data.body_pos_w[0, self.strict_hand], self.robot.data.joint_pos[0, self.arm]))
            if self.action is not None:
                values.append(self.action[0, :7])
        result = self.torch.cat(values).tolist()
        frame = {"blue": result[:3], "pink": result[3:6], "tcp": result[6:9], "fingers": result[9:11]}
        index = 11
        if self.action is not None:
            frame["gripper_command"] = result[index]
            index += 1
        if self.strict_hand is not None:
            frame.update(step=int(self.env.episode_length_buf[0]), hand=result[index:index + 3],
                         arm_position=result[index + 3:index + 10])
            if self.action is not None:
                frame["predicted_arm_target"] = result[index + 10:index + 17]
        return frame


def main():
    import h5py  # Load the Windows HDF5 DLL before Isaac Sim.
    import gymnasium as gym

    script, directory = (Path(arg).resolve() for arg in sys.argv[1:3])
    sys.argv = [str(script), *sys.argv[3:]]
    directory.mkdir(parents=True, exist_ok=False)
    rounds = int(sys.argv[sys.argv.index("--eval_rounds") + 1])
    public_source = os.environ.get("PAI_STOCK_PUBLIC_PROBE_SOURCE")
    strict_release = os.environ.get("PAI_STOCK_STRICT_PUBLIC") == "1"
    reset_rerenders = os.environ.get("PAI_STOCK_RESET_RERENDERS")
    motion_path = os.environ.get("PAI_STOCK_DIAGNOSTIC_STARTUP_MOTION")
    replay_path = os.environ.get("PAI_STOCK_REPLAY_TRACE")
    replay = json.loads(Path(replay_path).read_text(encoding="utf-8")) if replay_path else None
    if replay is not None and (public_source or motion_path or not strict_release or rounds != 1 or not replay["success"]):
        raise ValueError("The recorded replay requires one previously successful strict trace.")
    if motion_path and (not public_source or not strict_release or reset_rerenders is not None):
        raise ValueError("A fixed initial motion is only available in the natural-reset strict diagnostic.")
    initial_motion = (json.loads(Path(motion_path).read_text(encoding="utf-8"))["scene_independent_first_chunk"]
                      if motion_path else None)
    if os.environ.get("PAI_STOCK_STARTUP_CAPTURE") == "1":
        from capture_startup_render_pairs import install

        seed = int(sys.argv[sys.argv.index("--seed") + 1])
        if public_source or strict_release or reset_rerenders is not None or not 1 <= rounds <= 16:
            raise ValueError("Startup capture needs its own natural reset run of one to 16 rounds.")
        make = gym.make

        def make_with_startup_capture(*args, **kwargs):
            gym.make = make
            environment = make(*args, **kwargs)
            install(environment.unwrapped, kwargs["cfg"], directory, rounds, seed)
            return environment

        gym.make = make_with_startup_capture
        runpy.run_path(str(script), run_name="__main__")
        expected = {f"startup-{index:02}" for index in range(1, rounds + 1)}
        for extension in ("json", "npz"):
            if {path.stem for path in directory.glob(f"*.{extension}")} != expected:
                raise RuntimeError("Incomplete startup capture run.")
        return
    if reset_rerenders is not None:
        reset_rerenders = int(reset_rerenders)
        if not (public_source or replay) or reset_rerenders < 0:
            raise ValueError("Reset rerender diagnostics require a native public probe and a nonnegative count.")
    if strict_release and not (public_source or replay):
        raise ValueError("Strict termination with native resets requires a public source.")
    if public_source:
        from verify_v7_students import digest, read_log

        header, *rows = read_log(Path(public_source))
        seed = int(sys.argv[sys.argv.index("--seed") + 1])
        if (len(rows) != 16 or header["seed"] != seed or header["num_envs"] != 1
                or header["eval_sha256"] != digest(Path("eval/cup_stacking_eval.py"))
                or [row["episode"] for row in rows] != list(range(16)) or not 1 <= rounds <= len(rows)):
            raise ValueError("The native probe needs a complete public archive for this evaluator and seed.")
        plan = {f"public-{row['episode'] + 1:02d}": row for row in rows[:rounds]}
    elif replay:
        plan = {replay["scenario"]: replay}
    else:
        plan = dict(list(case_plan().items())[:rounds])
        if not 1 <= rounds == len(plan):
            raise ValueError("Expected one to nine planned episodes.")
    capture_cases = set(filter(None, os.environ.get("PAI_STOCK_LIGHT_FRAMES", "").split(",")))
    if replay:
        capture_cases.add(replay["scenario"])
    if capture_cases - plan.keys():
        raise ValueError("Requested camera capture for a case outside the rollout plan.")
    make = gym.make

    def make_traced(*args, **kwargs):
        gym.make = make
        if reset_rerenders is not None:
            kwargs["cfg"].num_rerenders_on_reset = reset_rerenders
        environment = make(*args, **kwargs)
        RolloutTrace(environment.unwrapped, kwargs["cfg"], directory, plan, capture_cases,
                     pin_resets=not bool(public_source), strict_release=strict_release,
                     initial_motion=initial_motion, recorded_replay=bool(replay))
        return environment

    gym.make = make_traced
    frame_stack_template = os.environ.get("PAI_ACT_FRAME_STACK_TEMPLATE")
    if frame_stack_template or replay:
        import importlib.util

        spec = importlib.util.spec_from_file_location("frame_stack_course_rollout", script)
        rollout = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = rollout
        spec.loader.exec_module(rollout)
        if replay:
            import torch

            class RecordedPolicy:
                def __init__(self, **_kwargs):
                    self.actions = torch.tensor([frame["predicted_arm_target"] + [frame["gripper_command"]]
                                                 for frame in replay["steps"]], dtype=torch.float32)
                    if self.actions.shape != (len(replay["steps"]), 8) or not torch.isfinite(self.actions).all():
                        raise ValueError("Expected one finite 8D action per recorded control step.")

                def reset(self):
                    self.step = 0

                def get_action(self, _observation):
                    if self.step >= len(self.actions):
                        raise RuntimeError("All recorded commands played without a strict success.")
                    action = self.actions[self.step:self.step + 1]
                    self.step += 1
                    return action

            rollout.LeRobotSyncPolicy = RecordedPolicy
        else:
            from frame_stacking_act import install_rollout

            install_rollout(rollout, Path(frame_stack_template))
        try:
            rollout.main()
        except Exception:
            import traceback

            traceback.print_exc()
            os._exit(1)
    else:
        runpy.run_path(str(script), run_name="__main__")
    assert {path.stem for path in directory.glob("*.json")} == set(plan)


if __name__ == "__main__":
    main()
