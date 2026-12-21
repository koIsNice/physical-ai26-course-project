"""Probe eval resets or record strict successes from selected eval coverage bins."""

import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

from collect_gap import OPEN_FINGER_M, STABLE_FRAMES, WRIST_CLEARANCE_M


EVAL_FILE = "eval/cup_stacking_eval.py"
TARGET_RANGES = {
    # The first recorded frame follows five settling steps; leave margin at grid edges.
    "pink-low-low": {"blue_cup": ((8.866, 8.894), (6.381, 6.414)),
                     "pink_cup": ((9.025, 9.065), (6.389, 6.425))},
    "pink-low-high": {"blue_cup": ((8.815, 8.850), (6.383, 6.417)),
                      "pink_cup": ((9.020, 9.064), (6.543, 6.576))},
}
LIGHT_RANGE = (2500.0, 5249.0)
KELVIN_RANGE = (3000.0, 4749.0)


def main():
    import h5py  # Load the wheel's HDF5 DLLs before Kit loads its own.

    generator_path = Path(sys.argv.pop(1)).resolve()
    metrics_path = Path(sys.argv.pop(1)).resolve()
    target = int(sys.argv.pop(1))
    sys.argv[0] = str(generator_path)
    spec = importlib.util.spec_from_file_location("course_generate", generator_path)
    generator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = generator
    spec.loader.exec_module(generator)

    import torch
    from simulator.tasks.external import resolve_task
    from simulator.utils.domain_randomization import randomize_light, reset_objects_apart
    from simulator.utils.rollout_log import file_sha256, start_factors

    args = generator.args_cli
    if args.record != bool(target) or args.num_envs != 1 or (args.record and not args.use_lerobot_recorder):
        raise ValueError("Use one environment and enable LeRobot recording only with a success target.")
    eval_task = resolve_task(EVAL_FILE)
    grid = None
    grid_source = os.environ.get("PAI_GRID_FILL_SOURCE")
    relative_grid = os.environ.get("PAI_RELATIVE_GRID") == "1"
    v6_quotas = os.environ.get("PAI_V6_QUOTAS") == "1"
    joint_grid = os.environ.get("PAI_JOINT_FILL_REPLAY")
    if grid_source:
        from fill_eval_grid import GridFill, apply_profile
        from fill_relative_grid import RelativeGridFill

        if joint_grid:
            from fill_joint_grid import JointGridFill

            grid = JointGridFill(joint_grid)
        elif v6_quotas:
            from fill_v6_quotas import V6QuotaFill

            grid = V6QuotaFill(grid_source)
        else:
            grid = (RelativeGridFill if relative_grid else GridFill)(grid_source)
    first_profile = grid.choose() if grid else next(iter(TARGET_RANGES)) if target else None
    if grid and first_profile is None:
        raise ValueError("This source already covers the eval grid.")
    stop_after_flush = False
    original_parser = generator.parse_env_cfg
    eval_cfg = None
    stack = None

    def set_ranges(terms, profile):
        if grid:
            apply_profile(terms, eval_cfg, profile, reset_objects_apart, randomize_light)
            return
        pose_term = next(term for term in terms if getattr(term, "func", None) is reset_objects_apart)
        for cup, xy in TARGET_RANGES[profile].items():
            initial = getattr(eval_cfg.scene, cup).init_state.pos
            for index, axis in enumerate(("x", "y")):
                pose_term.params["pose_ranges"][cup][axis] = tuple(value - initial[index] for value in xy[index])
        light_term = next(term for term in terms if getattr(term, "func", None) is randomize_light
                          or isinstance(getattr(term, "func", None), randomize_light))
        light_term.params["intensity_range"] = LIGHT_RANGE
        light_term.params["color_temperature_range"] = KELVIN_RANGE

    def use_eval_resets(_task, *args, **kwargs):
        nonlocal eval_cfg, stack
        eval_cfg = original_parser(eval_task, *args, **kwargs)
        stack = eval_cfg.terminations.success
        if target:
            set_ranges(list(vars(eval_cfg.events).values()), first_profile)
        return eval_cfg

    course_controller, device = generator.TASK_REGISTRY[args.task]

    class ProbeController(course_controller):
        def setup(self, env):
            super().setup(env)
            if joint_grid and not math.isclose(env.step_dt, 1 / 60, abs_tol=1e-8):
                raise ValueError("The joint coverage collector requires 60 Hz simulation steps.")
            self.env = env
            self.robot = env.scene["robot"]
            self.fingers, _ = self.robot.find_joints("panda_finger_joint.*")
            self.attempt = 0
            self.profile = first_profile
            self.accepted_counts = dict.fromkeys(TARGET_RANGES, 0)

        def reset(self):
            super().reset()
            self.start = None
            self.saved_start = None
            self.blue_reference_z = None
            self.stable = self.best_stable = self.lift_run = 0
            self.max_lift = 0.0
            self.lifted = self.aligned = self.geometry_seen = False
            self.step = 0

        def get_action(self, env):
            if self.start is None:
                self.started_at = perf_counter()
                self.start = start_factors(env.scene, eval_cfg, [0])[0]
            if grid and self.step == 5:
                self.saved_start = start_factors(env.scene, eval_cfg, [0])[0]
            if self._event == 2 and self._step_count == 0:
                self.blue_reference_z = env.scene["blue_cup"].data.root_pos_w[0, 2].item()
            return super().get_action(env)

        def advance(self):
            phase = self._event
            super().advance()
            env = self.env
            blue = env.scene["blue_cup"].data.root_pos_w[0]
            pink = env.scene["pink_cup"].data.root_pos_w[0]
            hand_z = self.robot.data.body_pos_w[0, self._ee_body_idx, 2]
            fingers = self.robot.data.joint_pos[0, self.fingers]
            stacked = stack.func(env, **stack.params)[0]
            dx, dy, dz, height, clearance, finger_min, geometry = torch.cat((
                blue - pink, blue[2:3], (hand_z - blue[2]).view(1),
                fingers.min().view(1), stacked.view(1),
            )).tolist()
            self.step += 1
            self.offset = [dx, dy, dz]
            self.clearance = clearance
            self.geometry_seen |= bool(geometry)
            self.stable = self.stable + 1 if geometry and finger_min >= OPEN_FINGER_M else 0
            self.best_stable = max(self.stable, self.best_stable)
            if self.blue_reference_z is not None:
                lift = height - self.blue_reference_z
                self.max_lift = max(self.max_lift, lift)
                self.lift_run = self.lift_run + 1 if lift >= 0.03 else 0
                self.lifted |= self.lift_run >= 12
                self.aligned |= phase <= 5 and self.lifted and lift >= 0.03 and max(abs(dx), abs(dy)) <= 0.02

        def success_mask(self, env):
            nonlocal stop_after_flush
            self.attempt += 1
            completed = self._event >= len(self._events_dt)
            accepted = completed and self.stable >= STABLE_FRAMES and self.clearance >= WRIST_CLEARANCE_M
            matching_start = not (v6_quotas or joint_grid) or grid.permits_save(self.profile, self.saved_start)
            accepted = accepted and matching_start
            if accepted:
                stage = "passed"
            elif not matching_start:
                stage = "start_outside_quota"
            elif not self.lifted:
                stage = "grasp_or_lift"
            elif not self.aligned:
                stage = "transport_or_alignment"
            elif not self.geometry_seen:
                stage = "place_geometry"
            else:
                stage = "release_stability_or_retreat"
            record = {
                "type": "attempt", "attempt": self.attempt, "start": self.start,
                "profile": self.profile,
                "first_frame_factors": self.saved_start,
                "duration_s": round(perf_counter() - self.started_at, 3), "steps": self.step,
                "accepted": accepted, "stage": stage, "geometry_seen": self.geometry_seen,
                "lifted": self.lifted, "aligned": self.aligned, "completed": completed,
                "max_lift_cm": round(self.max_lift * 100, 3),
                "final_offset_cm": [round(value * 100, 3) for value in self.offset],
                "final_stable_frames": self.stable, "max_stable_frames": self.best_stable,
                "hand_above_blue_cm": round(self.clearance * 100, 3),
                "start_spacing_cm": round(math.dist(*(p[:2] for p in self.start["object_position"].values())) * 100, 3),
            }
            print("EVAL_PROBE " + json.dumps(record), flush=True)
            writer.write(json.dumps(record) + "\n")
            writer.flush()
            if grid:
                grid.feedback(self.profile, accepted, self.saved_start)
                self.profile = grid.choose()
                stop_after_flush = self.profile is None
                if self.profile is not None:
                    terms = [env.event_manager.get_term_cfg(name) for name in env.event_manager.active_terms["reset"]]
                    set_ranges(terms, self.profile)
            elif target:
                self.accepted_counts[self.profile] += int(accepted)
                profiles = list(TARGET_RANGES)
                alternate = (profiles.index(self.profile) + 1) % len(profiles)
                self.profile = min(profiles[alternate:] + profiles[:alternate], key=self.accepted_counts.get)
                terms = [env.event_manager.get_term_cfg(name) for name in env.event_manager.active_terms["reset"]]
                set_ranges(terms, self.profile)
            return torch.tensor([accepted], dtype=torch.bool, device=env.device)

    generator.parse_env_cfg = use_eval_resets
    generator.TASK_REGISTRY[args.task] = (ProbeController, device)
    if target:
        finish_episode = generator._on_episode_done

        def finish_collection_episode(*args, **kwargs):
            index, recorded, started, stop, successes = finish_episode(*args, **kwargs)
            return index, recorded, started, stop or (stop_after_flush if grid else recorded >= target), successes

        generator._on_episode_done = finish_collection_episode
    with metrics_path.open("x", encoding="utf-8") as writer:
        writer.write(json.dumps({
            "type": "header", "eval_file": EVAL_FILE, "eval_sha256": file_sha256(EVAL_FILE),
            "seed": args.seed, "attempts": args.num_demos, "num_envs": args.num_envs, "record": args.record,
            "grid_source": grid_source,
            "relative_grid": relative_grid,
            "v6_quotas": v6_quotas,
            "joint_grid_replay": joint_grid,
            "wall_step_limit_hz": args.step_hz,
            "target_successes": target if not grid else None, "profiles": TARGET_RANGES if target and not grid else None,
            "light_range": LIGHT_RANGE if target and not grid else None,
            "kelvin_range": KELVIN_RANGE if target and not grid else None,
        }) + "\n")
        writer.flush()
        generator.main()
    with metrics_path.open(encoding="utf-8") as metrics:
        next(metrics)
        records = [json.loads(line) for line in metrics]
        if target and not grid and sum(row["accepted"] for row in records) < target:
            raise RuntimeError("The course generator stopped below the requested number of strict successes.")
        if not target and len(records) != args.num_demos:
            raise RuntimeError("The course generator stopped before all attempts finished.")


if __name__ == "__main__":
    main()
