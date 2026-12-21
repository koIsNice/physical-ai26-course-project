"""Three learned completion scores from the deployed camera and joint observations."""

import json
from pathlib import Path

import cv2
import numpy as np

from calibrate_cup_wrist import wrist_estimate
from compare_v6_grasps import franka_kinematics
from cup_rgb_locator import CupLocator, held_blue_features, predict, wrist_pixels
from phased_act_data import PHASES
from vision_cup_policy import PINK_SURFACE


INTERVAL = 4
CONFIRMATIONS = 2


def compact_color(rgb):
    # Average the blue and pink masks over a coarse image grid.
    hsv = cv2.cvtColor(cv2.resize(rgb, (96, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, (86, 55, 35), (125, 255, 255))
    pink = cv2.inRange(hsv, (132, 65, 35), (179, 255, 255))
    return np.concatenate([cv2.resize(mask.astype(np.float32) / 255, (6, 4),
                                      interpolation=cv2.INTER_AREA).ravel() for mask in (blue, pink)])


class CompletionFeatures:
    def __init__(self, calibration, urdf):
        self.locator = CupLocator(calibration)
        self.pink_wrist = np.asarray(calibration["wrist"]["pink"])
        self.held = calibration["held_blue"]
        self.poses = franka_kinematics(urdf, with_jacobian=True)

    @staticmethod
    def plausible(p):
        return p is not None and 8.98 <= p[0] <= 9.22 and 6.36 <= p[1] <= 6.60

    def observe(self, front, wrist, joints):
        hands, _, rotations, _ = self.poses(joints[None, :7])
        hand, rotation = hands[0], rotations[0]
        gap = float(joints[7:9].sum())
        pixels = wrist_pixels(wrist)
        pink_pixel = pixels.get("pink")
        pink_wrist = wrist_estimate(pink_pixel, hand, rotation, self.pink_wrist) if pink_pixel is not None else None
        detected = self.locator.locate(front)
        pink_front = detected.get("pink")
        held_pixel = held_blue_features(wrist, gap)
        offset = rotation @ predict(held_pixel, self.held) if held_pixel is not None else None
        if offset is None or np.linalg.norm(offset[:2]) > .05 or not -.13 <= offset[2] <= -.05:
            offset = None
        return hand, gap, pixels, pink_wrist, pink_front, detected.get("blue"), offset

    def anchor(self, front, wrist, joints):
        _, _, _, pink_wrist, pink_front, _, _ = self.observe(front, wrist, joints)
        if self.plausible(pink_wrist):
            return pink_wrist
        return pink_front if self.plausible(pink_front) else None

    def encode(self, front, wrist, joints, initial_pink):
        hand, gap, pixels, pink_wrist, pink_front, blue_front, offset = self.observe(front, wrist, joints)
        pink = initial_pink
        if self.plausible(pink_wrist) and (pink is None or np.linalg.norm(pink_wrist - pink) < .05):
            pink = pink_wrist
        if pink is None and self.plausible(pink_front):
            pink = pink_front
        blue = hand + (offset if offset is not None else (0, 0, -.085))
        relative_xy = blue[:2] - pink if pink is not None else (0, 0)
        front_xy = blue_front - pink if blue_front is not None and pink is not None else (0, 0)
        features = np.r_[joints, hand - [9, 6.5, PINK_SURFACE], gap,
                         pink is not None, offset is not None, blue[2] - PINK_SURFACE,
                         relative_xy, front_xy, blue_front is not None,
                         self.plausible(pink_wrist), self.plausible(pink_front)]
        wrist_features = []
        for color in ("blue", "pink"):
            pix = pixels.get(color)
            wrist_features.extend((0., 0., 0., 0.) if pix is None else
                                  (1., pix[0]/640, pix[1]/480, np.log1p(pix[2])/12))
        features = np.r_[features, wrist_features, compact_color(front), compact_color(wrist)]
        return features.astype(np.float32), gap, blue, relative_xy if pink is not None else None


class CompletionHeads:
    def __init__(self, artifact):
        data = json.loads(Path(artifact).read_text(encoding="utf-8"))
        self.heads = data["heads"]
        self.thresholds = [self.heads[name]["threshold"] for name in PHASES]
        for head in self.heads.values():
            for key in ("mean", "scale", "w1", "b1", "w2", "b2"):
                head[key] = np.asarray(head[key], dtype=np.float32)

    def probability(self, phase, features):
        head = self.heads[PHASES[phase]]
        x = np.clip((features - head["mean"]) / head["scale"], -6, 6)
        hidden = np.maximum(head["w1"] @ x + head["b1"], 0.)
        logit = float((head["w2"] @ hidden + head["b2"]).item())
        return float(1 / (1 + np.exp(-np.clip(logit, -45, 45))))


class LearnedPhaseRouter:
    def __init__(self, calibration, urdf, weights):
        self.features = CompletionFeatures(calibration, urdf)
        self.heads = CompletionHeads(weights)
        self.reset()

    def reset(self):
        self.step = 0
        self.phase = 0
        self.completed = False
        self.votes = self.lost = 0
        self.initial = []
        self.transitions = []
        self.events = []

    def needs_images(self):
        return not self.completed and self.step % INTERVAL == 0

    def update(self, front, wrist, joints):
        self.step += 1
        if front is None:
            return
        if len(self.initial) < 3 and self.step <= 25:
            pink = self.features.anchor(front, wrist, joints)
            if pink is not None:
                self.initial.append(pink)
        anchor = np.median(self.initial, axis=0) if self.initial else None
        x, gap, blue, xy = self.features.encode(front, wrist, joints, anchor)
        probability = self.heads.probability(self.phase, x)
        self.votes = self.votes + 1 if probability >= self.heads.thresholds[self.phase] else 0
        self.lost = self.lost + 1 if self.phase == 1 and not .027 <= gap <= .074 else 0
        if self.lost >= 3:
            self.advance(0, probability, gap, blue, xy, "lost_grip")
        elif self.votes >= CONFIRMATIONS and self.phase < 2:
            self.advance(self.phase + 1, probability, gap, blue, xy, "learned_completion")
        elif self.votes >= CONFIRMATIONS:
            self.completed = True
            self.events.append({"type": "task_done", "step": self.step, "probability": probability})

    def advance(self, target, probability, gap, blue, xy, reason):
        event = {"type": "switch", "step": self.step, "from": PHASES[self.phase], "to": PHASES[target],
                 "probability": probability, "finger_gap_m": gap, "blue_z_estimate_m": float(blue[2]),
                 "pink_xy_error_estimate_m": float(np.linalg.norm(xy)) if xy is not None else None, "reason": reason}
        self.transitions.append(event)
        self.events.append(event)
        self.votes = self.lost = 0
        self.phase = target
