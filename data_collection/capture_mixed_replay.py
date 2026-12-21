"""Save camera pairs and per-step physics for a diagnostic rollout replay."""

import json

import numpy as np
from PIL import Image

from rollout_policy import CAPTURE_SIZE, CAPTURE_STRIDE


def save_camera_pair(observation, path):
    width, height = CAPTURE_SIZE
    pair = Image.new("RGB", (2 * width, height))
    for i, camera in enumerate(("front", "wrist")):
        pixels = observation[camera][0].cpu().numpy()
        image = Image.fromarray(pixels).resize(CAPTURE_SIZE, Image.Resampling.BILINEAR)
        pair.paste(image, (i * width, 0))
    pair.save(path, compress_level=1)


class ReplayCapture:
    def __init__(self, directory, stride=CAPTURE_STRIDE, start_step=1, trace_only=False, capture_placement_inputs=False):
        self.directory = directory
        (directory.parent if trace_only else directory).mkdir(parents=True, exist_ok=trace_only)
        self.trajectory = []
        self.stride = stride
        self.start_step = start_step
        self.trace_only = trace_only
        self.capture_placement_inputs = capture_placement_inputs
        self.initial_policy_observation = None
        self.placement_inputs = {}

    @staticmethod
    def _copy_policy_observation(observation):
        return {key: observation[key][0].detach().cpu().contiguous().numpy().copy()
                for key in ("front", "wrist", "joint_pos") if key in observation}

    def record_initial_policy_observation(self, observation):
        self.initial_policy_observation = self._copy_policy_observation(observation)
        return self.initial_policy_observation

    def record_placement_observation(self, step, observation, action_grip, *, fresh_prediction=False):
        if not self.trajectory or len(self.placement_inputs) == 5:
            return
        previous = self.trajectory[-1]
        if previous["step"] != step - 1:
            return
        relative = np.asarray(previous["blue"]) - np.asarray(previous["pink"])
        fingers = previous["fingers"]
        held = previous["gripper_command"] < 0 and .035 <= sum(fingers) <= .065
        phase = None
        if held and "open_command" not in self.placement_inputs and action_grip.item() >= 0:
            phase = "open_command"
        elif held and "high_centered" not in self.placement_inputs and relative[2] >= .14 and np.abs(relative[:2]).max() <= .02:
            phase = "high_centered"
        elif held and "low_near_target" not in self.placement_inputs and .08 <= relative[2] <= .12 and np.abs(relative[:2]).max() <= .04:
            phase = "low_near_target"
        elif ("open_command" in self.placement_inputs and "opened_fingers" not in self.placement_inputs
              and all(gap >= .035 for gap in fingers)):
            phase = "opened_fingers"
        centered_inference = (fresh_prediction and held and "centered_inference" not in self.placement_inputs
                              and .08 <= relative[2] <= .10 and np.abs(relative[:2]).max() <= .02)
        if phase is not None or centered_inference:
            metadata = {"action_step": step, "observation_step": previous["step"],
                        "cup_offset_cm": (100 * relative).round(4).tolist(),
                        "finger_gap_cm": round(100 * sum(fingers), 4),
                        "fresh_policy_inference": fresh_prediction}
            snapshot = (metadata, self._copy_policy_observation(observation))
            if phase is not None:
                self.placement_inputs[phase] = snapshot
            if centered_inference:
                self.placement_inputs["centered_inference"] = snapshot

    def record(self, step, observation, blue, pink, hand, fingers, command, *, tcp, hand_quat,
               blue_quat, pink_quat, blue_velocity, pink_velocity, **joints):
        self.trajectory.append({"step": step, "blue": blue, "pink": pink, "hand": hand,
                                "tcp": tcp, "hand_quat_w": hand_quat,
                                "blue_quat_w": blue_quat, "pink_quat_w": pink_quat,
                                "blue_velocity": blue_velocity, "pink_velocity": pink_velocity,
                                "fingers": fingers, "gripper_command": command, **joints})
        if self.trace_only or step % self.stride != 0:
            return
        save_camera_pair(observation, self.directory / f"{step:05}.png")

    def finish(self, path):
        path.write_text(json.dumps(self.trajectory) + "\n", encoding="utf-8")
        if self.initial_policy_observation is not None:
            np.savez(path.with_name("initial-observation.npz"), **self.initial_policy_observation)
        if self.placement_inputs:
            images = {f"{phase}__{key}": frame for phase, (_, obs) in self.placement_inputs.items()
                      for key, frame in obs.items()}
            events = {phase: metadata for phase, (metadata, _) in self.placement_inputs.items()}
            np.savez(path.with_name("placement-observations.npz"), **images)
            path.with_name("placement-observations.json").write_text(json.dumps(events, indent=2) + "\n", encoding="utf-8")
