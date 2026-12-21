"""Collect teacher descent labels from actual ACT-held states in Isaac Sim."""

from collections import deque

import numpy as np


class StockActStudent:
    def __init__(self, checkpoint, device):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        config = PreTrainedConfig.from_pretrained(str(checkpoint), local_files_only=True)
        if config.type != "act" or config.n_action_steps != 25 or config.n_obs_steps != 1:
            raise ValueError("Expected the 25-action ACT from the strict evaluation.")
        config.device = str(device)
        config.pretrained_backbone_weights = None
        self.policy = ACTPolicy.from_pretrained(str(checkpoint), config=config, local_files_only=True).to(device).eval()
        override = {"device_processor": {"device": str(device)}}
        self.preprocess, self.postprocess = make_pre_post_processors(
            config, pretrained_path=str(checkpoint), preprocessor_overrides=override, postprocessor_overrides=override)
        self.image_features = config.image_features

    def reset(self):
        self.policy.reset()

    def get_action(self, observation):
        from lerobot.async_inference.helpers import prepare_image, resize_robot_observation_image

        model_input = {"observation.state": observation["joint_pos"][0]}
        for name, feature in self.image_features.items():
            raw = observation[name.removeprefix("observation.images.")][0]
            model_input[name] = prepare_image(resize_robot_observation_image(raw, feature.shape))
        return self.postprocess(self.policy.select_action(self.preprocess(model_input)))


class DescentHandoffWitness:
    def __init__(self):
        self.heights = deque(maxlen=24)
        self.handoff = None
        self.descent = None
        self.low_frames = 0

    def observe_student(self, next_step, blue, pink, palm, gap, command):
        offset = np.asarray(blue) - np.asarray(pink)
        palm_offset_z = float(palm[2] - blue[2])
        aligned = bool((np.abs(offset[:2]) <= .02).all())
        if command >= 0 or not .035 <= gap <= .065 or not aligned or not .15 <= offset[2] <= .24 or not .065 <= palm_offset_z <= .105:
            self.heights.clear()
            return False
        self.heights.append(float(offset[2]))
        if len(self.heights) != self.heights.maxlen or self.heights[0] - float(offset[2]) > .01:
            return False
        self.handoff = {"step": next_step, "first_training_step": next_step, "offset_m": offset.tolist(),
                        "finger_gap_m": gap, "palm_above_blue_m": palm_offset_z,
                        "held_high_history_m": list(self.heights)}
        return True

    def observe_teacher(self, step, blue, pink, gap, command):
        if self.handoff is None:
            raise RuntimeError("The student has not reached a valid held descent handoff.")
        offset = np.asarray(blue) - np.asarray(pink)
        aligned = bool((np.abs(offset[:2]) <= .02).all())
        holding = command < 0 and .035 <= gap <= .065
        self.low_frames = self.low_frames + 1 if aligned and holding and .08 <= offset[2] <= .12 else 0
        if self.low_frames >= 6 and self.descent is None:
            self.descent = {"step": step, "offset_m": offset.tolist(), "finger_gap_m": gap}

    def begin_teacher(self, teacher, state, blue, pink, gap):
        palm, _, rotation, _ = teacher.kinematics(np.asarray(state[:7])[None, :])
        palm = palm[0]
        teacher.blue = np.asarray(blue[:2]).copy()
        teacher.pink = np.asarray(pink[:2]).copy()
        teacher.grasp_offset = teacher.blue - palm[:2]
        teacher.grasp_height_m = float(palm[2] - blue[2])
        teacher.rotation = rotation[0].copy()
        teacher.advance("lower", palm, gap)

    @property
    def complete(self):
        return self.descent is not None
