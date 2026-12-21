"""Run the course collector with targeted reset ranges and a pre-save success check."""

import importlib.util
import json
import os
from pathlib import Path
import sys

TASK = "HCIS-CupStacking-SingleArm-v0"
BLUE_RANGES = {
    "blue-low-low": ((8.915, 8.935), (6.485, 6.505)),
    "blue-high-high": ((8.958, 8.972), (6.533, 6.548)),
}
PINK_RANGE = ((9.109, 9.115), (6.470, 6.475))
STABLE_FRAMES = 30
OPEN_FINGER_M = 0.035
WRIST_CLEARANCE_M = 0.12


def main():
    target = os.environ["PAI_CUP_GAP"]
    generator_path = Path(sys.argv[1]).resolve()
    sys.argv = [str(generator_path), *sys.argv[2:]]
    module_spec = importlib.util.spec_from_file_location("course_generate", generator_path)
    generator = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = generator
    module_spec.loader.exec_module(generator)

    import torch
    from simulator.utils.domain_randomization import randomize_light, reset_objects_apart

    parse_env_cfg = generator.parse_env_cfg
    task_success = None

    def targeted_env_cfg(*args, **kwargs):
        nonlocal task_success
        cfg = parse_env_cfg(*args, **kwargs)
        task_success = cfg.terminations.success
        ranges = {"blue_cup": BLUE_RANGES[target], "pink_cup": PINK_RANGE}
        pose_events = [
            term for term in vars(cfg.events).values()
            if getattr(term, "func", None) is reset_objects_apart
        ]
        light_events = [
            term for term in vars(cfg.events).values()
            if getattr(term, "func", None) is randomize_light
            and term.params["asset_cfg"].name == "rect_light"
        ]
        if len(pose_events) != 1 or len(light_events) != 1:
            raise RuntimeError("Could not identify the course's Cup Stacking reset events")
        for name, bounds in ranges.items():
            start = getattr(cfg.scene, name).init_state.pos
            offsets = pose_events[0].params["pose_ranges"][name]
            for i, axis in enumerate(("x", "y")):
                offsets[axis] = tuple(value - start[i] for value in bounds[i])
        light_events[0].params["intensity_range"] = (5100.0, 5400.0)
        light_events[0].params["color_temperature_range"] = (5350.0, 5550.0)
        print(f"TARGET {target}: {ranges}, light=5100..5400, 5350..5550 K", flush=True)
        return cfg

    course_controller, device = generator.TASK_REGISTRY[TASK]

    class CheckedController(course_controller):
        def setup(self, env):
            super().setup(env)
            self.audit_env = env
            self.robot = env.scene["robot"]
            self.finger_ids, _ = self.robot.find_joints("panda_finger_joint.*")
            self.audit_attempt = 0

        def reset(self):
            super().reset()
            self.stable = 0

        def advance(self):
            super().advance()
            env = self.audit_env
            stacked = task_success.func(env, **task_success.params)
            open_fingers = (self.robot.data.joint_pos[:, self.finger_ids] >= OPEN_FINGER_M).all(dim=-1)
            self.stable = self.stable + 1 if bool((stacked & open_fingers).item()) else 0

        def success_mask(self, env):
            self.audit_attempt += 1
            blue = env.scene["blue_cup"].data.root_pos_w[0]
            pink = env.scene["pink_cup"].data.root_pos_w[0]
            offset = (blue - pink).tolist()
            wrist_clearance = (self.robot.data.body_pos_w[0, self._ee_body_idx, 2] - blue[2]).item()
            completed = self._event >= len(self._events_dt)
            accepted = completed and self.stable >= STABLE_FRAMES and wrist_clearance >= WRIST_CLEARANCE_M
            print("PRE_SAVE " + json.dumps({
                "target": target,
                "attempt": self.audit_attempt,
                "offset_cm": [round(part * 100, 3) for part in offset],
                "open_stable_frames": self.stable,
                "hand_above_blue_cm": round(wrist_clearance * 100, 3),
                "completed_all_phases": completed,
                "accepted": accepted,
            }), flush=True)
            return torch.tensor([accepted], dtype=torch.bool, device=env.device)

    generator.parse_env_cfg = targeted_env_cfg
    generator.TASK_REGISTRY[TASK] = (CheckedController, device)
    generator.main()


if __name__ == "__main__":
    main()
