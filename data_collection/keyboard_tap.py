"""Turn short UI key taps into finite course-controller inputs and log poses."""

import json
import os
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace

import gymnasium
import h5py  # Load h5py's own HDF5 DLLs before the GUI experience loads its copies.

from collect_gap import OPEN_FINGER_M, STABLE_FRAMES, WRIST_CLEARANCE_M


def main():
    script = Path(sys.argv[1]).resolve()
    telemetry = Path(os.environ["PAI_KEYBOARD_TELEMETRY"])
    inbox_path = os.environ.get("PAI_KEYBOARD_INBOX")
    inbox = Path(inbox_path) if inbox_path else None
    gap = os.environ.get("PAI_KEYBOARD_EVAL_GAP")
    profile_path = os.environ.get("PAI_KEYBOARD_GRID_PROFILE")
    profile = json.loads(Path(profile_path).read_text(encoding="utf-8-sig")) if profile_path else None
    strict = bool(gap or profile)
    make = gymnasium.make

    def make_with_view(*args, **kwargs):
        if profile:
            from fill_eval_grid import apply_profile
            from simulator.utils.domain_randomization import randomize_light, reset_objects_apart

            cfg = kwargs["cfg"]
            if profile.get("variant") == "ring22":
                cfg.num_rerenders_on_reset = 5
                for term in vars(cfg.events).values():
                    if "weights" in getattr(term, "params", {}):
                        term.params["weights"] = {"name": 1., "color": 0.}
            apply_profile(list(vars(cfg.events).values()), cfg, profile, reset_objects_apart, randomize_light)
        elif gap:
            from simulator.utils.domain_randomization import randomize_light, reset_objects_apart

            cfg = kwargs["cfg"]
            terms = list(vars(cfg.events).values())
            light = next(term for term in terms if getattr(term, "func", None) is randomize_light)
            illumination = (6400, 4100) if gap == "lighting" else (4950, 5650)
            light.params["intensity_range"] = (illumination[0],) * 2
            light.params["color_temperature_range"] = (illumination[1],) * 2
            if gap == "blue-position":
                pose = next(term for term in terms if getattr(term, "func", None) is reset_objects_apart)
                for cup, xy in {"blue_cup": (8.875, 6.511), "pink_cup": (9.070, 6.46)}.items():
                    initial = getattr(cfg.scene, cup).init_state.pos
                    for i, axis in enumerate(("x", "y")):
                        pose.params["pose_ranges"][cup][axis] = (xy[i] - initial[i],) * 2
        env = make(*args, **kwargs)
        if inbox is None:
            env.unwrapped.sim.set_camera_view(eye=(7.8, 5.75, 1.62), target=(9.0, 6.44, 1.06))
        import carb.input
        import simulator.devices as devices

        course_keyboard = devices.FrankaKeyboard

        class TapKeyboard(course_keyboard):
            def __init__(self, *args, **kwargs):
                self.pulse_width = 10
                self.pulses = {}
                self.last_sample = 0.0
                self.last_command = -1
                self.settle_frames = 0
                self.last_physics_step = -1
                self.stable_released = 0
                super().__init__(*args, **kwargs, frame="base")
                if strict:
                    self.finger_joint_ids, _ = self.robot_asset.find_joints("panda_finger_joint.*")

            def reset(self):
                self.pulses.clear()
                self.stable_released = 0
                super().reset()

            def _update_released_frames(self):
                step = self.env.common_step_counter
                if step == self.last_physics_step:
                    return
                self.last_physics_step = step
                scene = self.env.scene
                offset = (scene["blue_cup"].data.root_pos_w[0] - scene["pink_cup"].data.root_pos_w[0]).tolist()
                opened = (self.robot_asset.data.joint_pos[0, self.finger_joint_ids] >= OPEN_FINGER_M).all().item()
                good = opened and max(abs(offset[0]), abs(offset[1])) <= 0.02 and 0.08 <= offset[2] <= 0.10
                self.stable_released = self.stable_released + 1 if good else 0

            def _on_keyboard_event(self, event, *args, **kwargs):
                key = event.input.name
                if key in self._POSE_KEY_DELTAS:
                    if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                        self.pulses[key] = self.pulse_width
                        print(f"TAP {key} for {self.pulse_width} steps", flush=True)
                    return
                if event.type == carb.input.KeyboardEventType.KEY_PRESS and key in ("F7", "F8"):
                    self.pulse_width = 10 if key == "F7" else 2
                    print(f"TAP length: {self.pulse_width} steps", flush=True)
                    return
                return super()._on_keyboard_event(event, *args, **kwargs)

            def _read_background_key(self):
                if inbox is None or not inbox.exists():
                    return
                try:
                    command = json.loads(inbox.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError):
                    return
                if command["id"] <= self.last_command:
                    return
                self.last_command = command["id"]
                key = command["key"].upper()
                if key == "STOP" and profile and profile.get("keyboard23"):
                    import signal
                    signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
                    return
                if strict and key == "R":
                    self.stable_released = 0
                if key not in (*self._POSE_KEY_DELTAS, "B", "C", "M", "N", "R"):
                    raise ValueError(f"Unsupported keyboard command: {key}")
                if key == "N":
                    scene = self.env.scene
                    offset = (scene["blue_cup"].data.root_pos_w[0] - scene["pink_cup"].data.root_pos_w[0]).tolist()
                    if max(abs(offset[0]), abs(offset[1])) > 0.02 or not 0.08 <= offset[2] <= 0.10:
                        print(f"Refused N: cup offset {offset} does not meet the course success criterion.", flush=True)
                        return
                    if self._delta_action[6] < 0:
                        print("Refused N: open the gripper before saving.", flush=True)
                        return
                    if strict:
                        clearance = (self.robot_asset.data.body_pos_w[0, self._body_idx, 2]
                                     - scene["blue_cup"].data.root_pos_w[0, 2]).item()
                        if self.stable_released < STABLE_FRAMES or clearance < WRIST_CLEARANCE_M:
                            print(f"Refused N: {self.stable_released} stable steps, clearance {clearance:.3f} m.", flush=True)
                            return
                        print(f"Strict keyboard save: {self.stable_released} stable steps, clearance {clearance:.3f} m.", flush=True)
                self.pulse_width = min(100, max(1, int(command.get("steps", 10))))
                self.settle_frames = self.pulse_width + 24
                print(f"Background key {self.last_command}: {key} ({self.pulse_width} steps)", flush=True)
                event = SimpleNamespace(
                    type=carb.input.KeyboardEventType.KEY_PRESS, input=SimpleNamespace(name=key)
                )
                self._on_keyboard_event(event)

            def advance(self):
                action = super().advance()
                if inbox is not None and self.settle_frames <= 0:
                    return None
                if self.settle_frames > 0:
                    self.settle_frames -= 1
                return action

            def get_device_state(self):
                if strict:
                    self._update_released_frames()
                self._read_background_key()
                self._delta_action[:6] = 0
                for key, count in tuple(self.pulses.items()):
                    self._delta_action[:6] += self._POSE_KEY_DELTAS[key]
                    if count == 1:
                        del self.pulses[key]
                    else:
                        self.pulses[key] = count - 1
                action = super().get_device_state()
                now = time.monotonic()
                if now - self.last_sample >= 0.35:
                    self.last_sample = now
                    scene = self.env.scene
                    state = {
                        "step": int(self.env.common_step_counter),
                        "gap": float(self.robot_asset.data.joint_pos[0, -2:].sum()),
                        "damping": self.robot_asset.root_physx_view.get_dof_dampings()[0].tolist(),
                        "hand": self.robot_asset.data.body_pos_w[0, self._body_idx].tolist(),
                        "hand_quat_w": self.robot_asset.data.body_quat_w[0, self._body_idx].tolist(),
                        "tool": scene["ee_frame"].data.target_pos_w[0].tolist(),
                        "blue_cup": scene["blue_cup"].data.root_pos_w[0].tolist(),
                        "pink_cup": scene["pink_cup"].data.root_pos_w[0].tolist(),
                        "fingers": action[-1].item(),
                        "command": self.last_command,
                        "settle_remaining": self.settle_frames,
                        "stable_released_frames": self.stable_released,
                    }
                    with telemetry.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(state) + "\n")
                return action

        devices.FrankaKeyboard = TapKeyboard
        return env

    gymnasium.make = make_with_view
    sys.argv = [str(script), *sys.argv[2:]]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
