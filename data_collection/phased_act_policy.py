"""Switch between ACT specialists using only observations available to the policy."""

from collections import deque
import json
from pathlib import Path

import numpy as np

from calibrate_cup_wrist import wrist_estimate
from compare_v6_grasps import URDF, franka_kinematics
from cup_rgb_locator import CupLocator, held_blue_features, predict, wrist_pixels
from phased_act_data import LIFT_M, NEAR_PINK_M, PHASES
from vision_cup_policy import BLUE_SURFACE, PINK_SURFACE


class PhaseRouter:
    def __init__(self, calibration, urdf):
        self.locator = CupLocator(calibration)
        self.held_model = calibration["held_blue"]
        self.pink_wrist = np.asarray(calibration["wrist"]["pink"])
        self.poses = franka_kinematics(urdf, with_jacobian=True)
        self.reset()

    def reset(self):
        self.phase = 0
        self.step = 0
        self.lift_frames = self.align_frames = 0
        self.last_blue_seen = -1000
        self.last_hold_seen = -1000
        self.pink_front = deque(maxlen=9)
        self.pink_start_wrist = deque(maxlen=9)
        self.pink_refinements = deque(maxlen=9)
        self.cup_offsets = deque(maxlen=9)
        self.transitions = []

    @staticmethod
    def plausible_pink(pink):
        return pink is not None and 8.98 <= pink[0] <= 9.22 and 6.36 <= pink[1] <= 6.60

    def initial_pink(self):
        if len(self.pink_start_wrist) >= 3:
            return np.median(self.pink_start_wrist, axis=0)
        return np.median(self.pink_front, axis=0) if self.pink_front else None

    def pink_prior(self):
        initial = self.initial_pink()
        if len(self.pink_refinements) < 3:
            return initial
        return np.median(self.pink_refinements, axis=0)

    def find_wrist_pink(self, wrist, palm, rotation):
        pixels = wrist_pixels(wrist).get("pink")
        return None if pixels is None else wrist_estimate(pixels, palm, rotation, self.pink_wrist)

    def update(self, front, wrist, joints):
        self.step += 1
        if self.phase == 2:
            return
        palms, _, rotations, _ = self.poses(joints[None, :7])
        palm, rotation = palms[0], rotations[0]
        gap = float(joints[7:9].sum())
        held_gap = .027 <= gap <= .074

        if self.step % 4 == 1:
            initial = self.initial_pink()
            if self.phase == 0 and (self.step <= 33 or initial is None):
                pink = self.locator.locate(front).get("pink")
                if self.plausible_pink(pink):
                    self.pink_front.append(pink)
                wrist_pink = self.find_wrist_pink(wrist, palm, rotation)
                if self.plausible_pink(wrist_pink):
                    self.pink_start_wrist.append(wrist_pink)
            if held_gap:
                pixels = held_blue_features(wrist, gap)
                if pixels is not None:
                    self.last_blue_seen = self.step
                    offset = rotation @ predict(pixels, self.held_model)
                    if np.linalg.norm(offset[:2]) <= .035 and -.110 <= offset[2] <= -.065:
                        self.cup_offsets.append(offset)
            if self.phase == 1:
                wrist_pink = self.find_wrist_pink(wrist, palm, rotation)
                pink = (wrist_pink if self.plausible_pink(wrist_pink)
                        else self.locator.locate_pink_after_lift(front))
                if self.plausible_pink(pink) and (initial is None or np.linalg.norm(pink - initial) <= .035):
                    self.pink_refinements.append(pink)

        if held_gap:
            self.last_hold_seen = self.step
        offset = (np.median(self.cup_offsets, axis=0) if self.cup_offsets
                  else np.array([0., 0., -.085]))
        estimated_blue = palm + offset
        recently_seen = self.step - self.last_blue_seen <= 48
        if self.phase == 0:
            raised = estimated_blue[2] >= BLUE_SURFACE + LIFT_M
            self.lift_frames = self.lift_frames + 1 if held_gap and recently_seen and raised else 0
            if self.lift_frames >= 6:
                self.advance(1, gap, estimated_blue, None, "held_and_lifted")
            return
        if self.step - self.last_hold_seen >= 12:
            self.cup_offsets.clear()
            self.last_blue_seen = -1000
            self.lift_frames = self.align_frames = 0
            self.advance(0, gap, estimated_blue, None, "lost_grip")
            return

        pink = self.pink_prior()
        error = None if pink is None else float(np.linalg.norm(estimated_blue[:2] - pink))
        near = error is not None and error <= NEAR_PINK_M
        high = estimated_blue[2] >= PINK_SURFACE + .09
        self.align_frames = self.align_frames + 1 if held_gap and near and high else 0
        if self.align_frames >= 6:
            self.advance(2, gap, estimated_blue, error, "carrying_near_pink")

    def advance(self, phase, finger_gap, blue, xy_error, reason):
        self.transitions.append({"step": self.step, "from": PHASES[self.phase], "to": PHASES[phase],
                                 "finger_gap_m": finger_gap, "blue_z_estimate_m": float(blue[2]),
                                 "pink_xy_error_estimate_m": xy_error, "reason": reason})
        self.phase = phase


def make_phased_policy(base, settings_path, switch_log, torch, *, completion_weights=None):
    settings = json.loads(Path(settings_path).read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parent
    calibration = json.loads((Path(settings_path).parent / "router-calibration.json").read_text(encoding="utf-8"))
    switch_log = Path(switch_log)

    class PhasedPolicy:
        def __init__(self, policy_type, pretrained_name_or_path, camera_infos,
                     actions_per_chunk, device, debug_policy_shapes=False):
            if policy_type != "act" or actions_per_chunk not in (None, 25):
                raise ValueError("The phase ACT comparison requires the 25-step evaluation cadence.")
            if completion_weights:
                from learned_phase_router import LearnedPhaseRouter

                self.router = LearnedPhaseRouter(calibration, root / URDF, completion_weights)
            else:
                self.router = PhaseRouter(calibration, root / URDF)
            self.experts = [base(policy_type, settings["experts"][PHASES[0]], camera_infos,
                                 actions_per_chunk, device, debug_policy_shapes)]
            # Keep the seed stream the same as loading a single stock ACT, including before the first public case.
            with torch.random.fork_rng(devices=[torch.device(device)]):
                for phase in PHASES[1:]:
                    self.experts.append(base(policy_type, settings["experts"][phase], camera_infos,
                                             actions_per_chunk, device, debug_policy_shapes))
            self.episode = 0

        @property
        def policy(self):
            return self.experts[self.router.phase].policy

        def reset(self):
            self.router.reset()
            for expert in self.experts:
                expert.reset()
            self.episode += 1
            self.log({"type": "reset", "episode": self.episode})

        def log(self, row):
            with switch_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

        def get_action(self, observations):
            joints = observations["joint_pos"]
            if joints.shape != (1, 9):
                raise ValueError("Phase routing expects one environment and nine measured joint values.")
            before = self.router.phase
            images = (None, None)
            if completion_weights:
                need_images = self.router.needs_images()
                event_count = len(self.router.events)
            else:
                need_images = self.router.phase != 2 and self.router.step % 4 == 0
            if need_images:
                images = tuple(observations[camera][0].detach().cpu().numpy() for camera in ("front", "wrist"))
            self.router.update(*images, joints[0].detach().cpu().numpy())
            if self.router.phase != before:
                self.experts[self.router.phase].reset()
                self.log({"type": "switch", "episode": self.episode, **self.router.transitions[-1]})
            elif completion_weights and len(self.router.events) > event_count:
                self.log({"episode": self.episode, **self.router.events[-1]})
            return self.experts[self.router.phase].get_action(observations)

    return PhasedPolicy
