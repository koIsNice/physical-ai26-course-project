"""Execute Cup Stacking from a learned RGB cup locator and Franka joint feedback."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from calibrate_cup_wrist import wrist_estimate
from compare_v6_grasps import URDF, franka_kinematics
from cup_rgb_locator import held_blue_features, predict, wrist_pixels
from cup_recovery import NEAR_RIM_GAP_M, NEAR_SEAT_GAP_M


PHASES = ("observe", "hover", "descend", "close", "lift", "carry", "lower", "release", "retreat", "hold")
BLUE_SURFACE = .9666
PINK_SURFACE = .9640
DEFAULT_SEAT_DESCENT_M_PER_STEP = .00038


def clipped(vector, radius):
    return vector * min(1, radius / max(np.linalg.norm(vector), 1e-9))


class VisionCupPolicy:
    def __init__(self, locator, wrist_models=None, release_gap_m=None, release_z_slack_m=None, held_blue=None,
                 place_xy_bias_m=(0., 0.), seat_gap_m=None):
        self.locator = locator
        self.wrist_models = wrist_models or {}
        self.release_gap_m = release_gap_m
        self.release_z_slack_m = release_z_slack_m
        self.held_blue = [np.asarray(value) for value in held_blue] if held_blue is not None else None
        self.place_xy_bias_m = np.asarray(place_xy_bias_m, dtype=float)
        if self.place_xy_bias_m.shape != (2,) or not np.isfinite(self.place_xy_bias_m).all():
            raise ValueError("Expected two finite world XY placement offsets in meters.")
        self.seat_gap_m = seat_gap_m
        self.kinematics = franka_kinematics(Path(__file__).resolve().parent / URDF, with_jacobian=True)
        self.reset()

    def reset(self):
        self.phase = "observe"
        self.step = self.elapsed = self.settled = self.attempt = 0
        self.samples = {}
        self.blue = self.pink = self.rotation = None
        self.grasp_offset = np.zeros(2)
        self.events = []
        self.last_palm = None
        self.last_target = None
        self.refinements = []
        self.wrist_refined = set()
        self.lost_frames = 0
        self.initial_wrist = set()
        self.release_pose = None
        self.release_joints = None
        self.grasp_height_m = .080
        self.palm_history = []
        self.grasp_estimates = []
        self.seat_start_z = None
        self.seat_descent_m_per_step = DEFAULT_SEAT_DESCENT_M_PER_STEP
        self.recovery_offset_m = None
        self.low_placement_recovery = False
        self.near_rim_recovery = False
        self.near_seat_recovery = False
        self.rim_height_bias_m = 0.
        self.rim_xy_bias_m = np.zeros(2)
        self.collection_realign_assist = False
        self.collection_realign_xy_bias_m = np.zeros(2)
        self.collection_cup_pair_m = None
        self.collection_recovery_gap_m = None
        self.require_seated_release = False
        self.seated_release_ready = False
        self.grasp_recovery_offset_m = None
        self.grasp_recovery_waypoints = False
        self.grasp_recovery_raise = False
        self.first_grasp_bias_m = None
        self.first_grasp_drift_m = None
        self.first_grasp_dwell_steps = 32

    def advance(self, phase, palm, finger_gap):
        self.events.append({"step": self.step, "phase": self.phase, "next": phase,
                            "palm": palm.tolist(), "gap_mm": float(finger_gap * 1000)})
        self.phase, self.elapsed, self.settled = phase, 0, 0
        self.lost_frames = 0

    def begin_regrasp_demonstration(self, joints, blue_xy, pink_xy):
        """Start a teacher demonstration at an observed empty grasp with measured cup poses."""
        palm, _, rotation, _ = self.kinematics(np.asarray(joints[:7])[None, :])
        yaw = np.arctan2(rotation[0, 1, 0], rotation[0, 0, 0])
        self.rotation = Rotation.from_euler("xyz", [np.pi, 0, yaw]).as_matrix()
        self.blue, self.pink = np.asarray(blue_xy).copy(), np.asarray(pink_xy).copy()
        self.wrist_refined.add(("blue", self.attempt))
        self.initial_wrist.add("pink")
        self.advance("hover", palm[0], sum(joints[7:9]))

    def observe_cups(self, observation, allowed):
        estimates = self.locator.locate(observation["front"][0].cpu().numpy())
        for color in allowed:
            if color in estimates:
                self.samples.setdefault(color, []).append(estimates[color])

    def refine_with_wrist(self, observation, name, palm, rotation):
        model = self.wrist_models.get(name)
        token = (name, self.attempt)
        if model is None or token in self.wrist_refined:
            return
        pixels = wrist_pixels(observation["wrist"][0].cpu().numpy()).get(name)
        if pixels is None:
            return
        fit = wrist_estimate(pixels, palm, rotation, np.asarray(model))
        prior = getattr(self, name)
        if fit is None or np.linalg.norm(fit - prior) > .075:
            return
        bucket = self.samples.setdefault(f"wrist-{name}-{self.attempt}", [])
        bucket.append(fit)
        if len(bucket) == 4:
            self.update_cup(name, "wrist", np.median(bucket, axis=0))
            self.wrist_refined.add(token)
            self.settled = 0

    def update_cup(self, name, view, estimate):
        prior = getattr(self, name)
        self.refinements.append({"step": self.step, "cup": name, "view": view,
                                 "prior": prior.tolist(), "updated": estimate.tolist()})
        setattr(self, name, estimate)

    def retry(self, palm, finger_gap):
        self.attempt += 1
        self.samples.pop("pink-lift", None)
        self.grasp_estimates.clear()
        self.advance("hover", palm, finger_gap)

    def observe_held_blue(self, observation, rotation, finger_gap):
        if self.held_blue is None:
            return
        pixels = held_blue_features(observation["wrist"][0].cpu().numpy(), finger_gap)
        if pixels is None:
            return
        offset = rotation @ predict(pixels, self.held_blue)
        if np.linalg.norm(offset[:2]) <= .025 and -.110 <= offset[2] <= -.065:
            self.grasp_estimates.append(offset)

    def get_action(self, observation):
        state = observation["joint_pos"][0]
        joints = state.detach().cpu().numpy()
        q = joints[:7]
        hand, _, rotations, jacobians = self.kinematics(q[None, :])
        palm, rotation, jacobian = hand[0], rotations[0], jacobians[0]
        self.last_palm = palm.tolist()
        self.palm_history = [*self.palm_history[-6:], palm.copy()]
        finger_gap = joints[7:9].sum()
        self.step += 1
        self.elapsed += 1
        action = np.r_[q, 1.]
        if self.phase == "observe":
            if self.elapsed >= 14 and self.elapsed % 3 == 2:
                self.observe_cups(observation, ("blue", "pink"))
                pixels = wrist_pixels(observation["wrist"][0].cpu().numpy())
                for color, observation_pixels in pixels.items():
                    if color in self.wrist_models:
                        estimate = wrist_estimate(observation_pixels, palm, rotation, np.asarray(self.wrist_models[color]))
                        if estimate is not None:
                            self.samples.setdefault(f"initial-{color}", []).append(estimate)
            if self.elapsed >= 29 and all(self.samples.get(color) for color in ("blue", "pink")):
                self.blue, self.pink = (np.median(self.samples[c], axis=0) for c in ("blue", "pink"))
                bounds = {"blue": (8.78, 9.025), "pink": (8.98, 9.23)}
                for color in ("blue", "pink"):
                    samples = self.samples.get(f"initial-{color}", [])
                    if len(samples) < 3:
                        continue
                    estimate = np.median(samples, axis=0)
                    lo, hi = bounds[color]
                    if lo <= estimate[0] <= hi and 6.36 <= estimate[1] <= 6.61:
                        self.update_cup(color, "wrist start", estimate)
                        self.initial_wrist.add(color)
                yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
                self.rotation = Rotation.from_euler("xyz", [np.pi, 0, yaw]).as_matrix()
                self.advance("hover", palm, finger_gap)
            return state.new_tensor(action)[None, :]

        if self.step % 3 == 0:
            if self.phase == "hover" and palm[2] < 1.22 and np.linalg.norm(palm[:2] - self.blue) < .08:
                self.refine_with_wrist(observation, "blue", palm, rotation)
            elif self.phase == "lift" and palm[2] > 1.17:
                self.observe_held_blue(observation, rotation, finger_gap)
                estimate = self.locator.locate_pink_after_lift(observation["front"][0].cpu().numpy())
                if estimate is not None:
                    self.samples.setdefault("pink-lift", []).append(estimate)
            elif self.phase == "carry" and self.settled >= 3 and "pink" not in self.initial_wrist:
                self.refine_with_wrist(observation, "pink", palm, rotation)
        grasp_xy = self.blue + np.array(((0., 0.), (.01, 0.), (-.01, 0.),
                                         (0., .012), (0., -.012)))[self.attempt]
        carry_xy = self.pink - self.grasp_offset + self.place_xy_bias_m + self.rim_xy_bias_m
        grasp_z = BLUE_SURFACE + (.082 if self.wrist_models else .080)
        if self.attempt == 0 and self.first_grasp_bias_m is not None:
            grasp_xy += self.first_grasp_bias_m[:2]
            grasp_z += self.first_grasp_bias_m[2]
            if self.phase == "close" and self.first_grasp_drift_m is not None:
                fraction = min(1., max(0., (self.elapsed - 16) / 20.))
                grasp_xy += fraction * self.first_grasp_drift_m
        transport_z = BLUE_SURFACE + .266
        place_z = (PINK_SURFACE + self.grasp_height_m + self.release_gap_m
                   if self.release_gap_m is not None else PINK_SURFACE + .080 + .100)
        correction_height = PINK_SURFACE + self.grasp_height_m + .140
        seat_z = place_z
        seat_limit = place_z
        if self.phase == "seat":
            seat_limit = PINK_SURFACE + self.grasp_height_m + self.seat_gap_m
            seat_z = max(seat_limit, self.seat_start_z - self.elapsed * self.seat_descent_m_per_step)
        retreat_xy = carry_xy if self.release_pose is None else self.release_pose[:2]
        targets = {
            "hover": (*grasp_xy, BLUE_SURFACE + .17), "descend": (*grasp_xy, grasp_z),
            "close": (*grasp_xy, grasp_z), "lift": (*grasp_xy, transport_z),
            "carry": (*carry_xy, transport_z), "lower": (*carry_xy, place_z),
            "seat": (*carry_xy, seat_z),
            "release": (*carry_xy, place_z), "retreat": (*retreat_xy, transport_z),
            "hold": (*retreat_xy, transport_z),
        }
        if self.recovery_offset_m is not None:
            shifted = carry_xy + self.recovery_offset_m
            if self.low_placement_recovery:
                offset_clearance = PINK_SURFACE + self.grasp_height_m + .167
                rim_z = PINK_SURFACE + self.grasp_height_m + (NEAR_RIM_GAP_M if self.near_rim_recovery else .112)
                rim_z += self.rim_height_bias_m
                offset_z = rim_z
                if self.near_seat_recovery:
                    offset_z += NEAR_SEAT_GAP_M - NEAR_RIM_GAP_M
                targets["recovery_offset_high"] = (*shifted, offset_clearance)
                targets["recovery_offset"] = (*shifted, offset_z)
                targets["recovery_raise"] = (*shifted, rim_z if self.near_seat_recovery else offset_clearance)
                targets["recovery_realign"] = (*carry_xy, rim_z if self.near_rim_recovery else transport_z)
            else:
                targets["recovery_offset"] = (*shifted, correction_height)
                targets["recovery_realign"] = (*carry_xy, correction_height - .008)
        if self.grasp_recovery_offset_m is not None:
            shifted = grasp_xy + self.grasp_recovery_offset_m
            if self.grasp_recovery_waypoints:
                targets["grasp_offset_hover"] = (*shifted, BLUE_SURFACE + .17)
                targets["grasp_offset"] = (*shifted, BLUE_SURFACE + .102)
                targets["grasp_realign"] = (*grasp_xy, BLUE_SURFACE + .102)
                targets["grasp_offset_raise"] = (*shifted, BLUE_SURFACE + .17)
                targets["grasp_realign_hover"] = (*grasp_xy, BLUE_SURFACE + .17)
            else:
                targets["grasp_offset"] = (*shifted, grasp_z + .006)
        target = np.array(targets[self.phase])
        if self.collection_realign_assist and self.phase == "recovery_realign":
            target[:2] += self.collection_realign_xy_bias_m
        measured_path = self.collection_cup_pair_m is not None
        if measured_path:
            pair = self.collection_cup_pair_m
            if self.phase == "recovery_realign":
                gap_target = self.collection_recovery_gap_m
            elif self.phase == "lower":
                gap_target = .108
            else:
                gap_target = max(.094, .108 - self.elapsed * self.seat_descent_m_per_step)
                if np.abs(pair[:2]).max() > .014 and pair[2] >= .100:
                    gap_target = .108
            correction = np.r_[-pair[:2], gap_target - pair[2]]
            if self.phase == "recovery_realign":
                correction[2] = np.clip(2.8 * correction[2] + .004, -.012, .026)
                correction[:2] *= np.clip((pair[2] - .106) / .010, .06, 1.)
            target = palm + correction
        self.last_target = target.tolist()
        carrying = self.phase in ("lift", "carry", "lower", "seat") or self.phase.startswith("recovery_")
        closed = self.phase == "close" or carrying
        error = target - palm
        angular = Rotation.from_matrix(self.rotation @ rotation.T).as_rotvec()
        transit = self.low_placement_recovery and self.phase in ("recovery_offset_high", "recovery_raise")
        xy_tol, z_tol, angle_tol = (.014, .013, .24) if transit else (.006, .008, .15)
        if np.linalg.norm(error[:2]) <= xy_tol and abs(error[2]) <= z_tol and np.linalg.norm(angular) <= angle_tol:
            self.settled += 1
        else:
            self.settled = 0
        if carrying:
            self.lost_frames = self.lost_frames + 1 if finger_gap < .028 else 0
            if self.lost_frames >= 6 and self.attempt < 4:
                self.retry(palm, finger_gap)
                return state.new_tensor(np.r_[q, 1.])[None, :]
        close_wait = self.first_grasp_dwell_steps if self.attempt == 0 else 32
        if self.phase == "close" and self.elapsed >= close_wait:
            if .034 <= finger_gap <= .068:
                self.grasp_offset = self.blue - palm[:2]
                self.grasp_height_m = np.clip(palm[2] - BLUE_SURFACE, .075, .100)
                self.advance("lift", palm, finger_gap)
            elif self.elapsed >= close_wait + 6 and self.attempt < 4:
                self.retry(palm, finger_gap)
        elif self.phase == "release":
            if self.elapsed >= 26:
                self.advance("retreat", palm, finger_gap)
            return state.new_tensor(np.r_[self.release_joints, 1.])[None, :]
        elif self.phase == "lower":
            reached = self.settled >= 6 or (self.elapsed >= 115 and np.linalg.norm(error[:2]) < .012 and
                                            -.017 < error[2] < .008)
            if self.release_gap_m is not None:
                reached = reached and len(self.palm_history) == 7 and np.linalg.norm(palm - self.palm_history[0]) <= .004
            if self.release_z_slack_m is not None:
                reached = reached and error[2] <= self.release_z_slack_m
            if measured_path:
                reached = self.settled >= 6 or (np.abs(pair[:2]).max() <= .009 and .104 <= pair[2] <= .114)
            if reached:
                if self.seat_gap_m is None:
                    self.release_pose, self.release_joints = palm.copy(), q.copy()
                    self.advance("release", palm, finger_gap)
                else:
                    self.seat_start_z = palm[2]
                    self.advance("seat", palm, finger_gap)
        elif self.phase == "seat":
            quiet = len(self.palm_history) == 7 and np.linalg.norm(palm - self.palm_history[0]) < .0025
            after_limit = self.elapsed >= max(0, (self.seat_start_z - seat_limit) / self.seat_descent_m_per_step) + 14
            if measured_path:
                after_limit = self.elapsed >= 30
            aligned = np.abs(error[:2]).max() <= .014 if measured_path else np.linalg.norm(error[:2]) < .012
            release_allowed = not self.require_seated_release or self.seated_release_ready
            if after_limit and quiet and aligned and release_allowed:
                self.release_pose, self.release_joints = palm.copy(), q.copy()
                self.advance("release", palm, finger_gap)
        elif (self.phase not in ("close", "release", "hold")
              and not (self.phase.startswith("recovery_") and self.low_placement_recovery)
              and self.settled >= (18 if self.phase == "carry" else 6)):
            if self.phase == "lift":
                if len(self.samples.get("pink-lift", [])) >= 3:
                    estimate = np.median(self.samples["pink-lift"][-15:], axis=0)
                    if "pink" not in self.initial_wrist:
                        self.update_cup("pink", "front after lift", estimate)
                    elif np.linalg.norm(estimate - self.pink) <= .025:
                        self.update_cup("pink", "front after lift", .85 * self.pink + .15 * estimate)
                if len(self.grasp_estimates) >= 4:
                    offset = np.median(self.grasp_estimates[-15:], axis=0)
                    self.grasp_offset, self.grasp_height_m = offset[:2], -offset[2]
                    self.refinements.append({"step": self.step, "cup": "blue", "view": "held wrist",
                                             "palm_to_cup_xyz_m": offset.tolist()})
            if self.phase == "hover" and self.attempt == 0 and self.grasp_recovery_offset_m is not None:
                next_phase = "grasp_offset_hover" if self.grasp_recovery_waypoints else "grasp_offset"
            elif self.phase == "grasp_offset_hover":
                next_phase = "grasp_offset"
            elif self.phase == "grasp_offset":
                if self.grasp_recovery_raise:
                    next_phase = "grasp_offset_raise"
                else:
                    next_phase = "grasp_realign" if self.grasp_recovery_waypoints else "descend"
            elif self.phase == "grasp_offset_raise":
                next_phase = "grasp_realign_hover"
            elif self.phase in ("grasp_realign", "grasp_realign_hover"):
                next_phase = "descend"
            elif self.phase == "carry" and self.recovery_offset_m is not None:
                next_phase = "recovery_offset_high" if self.low_placement_recovery else "recovery_offset"
            elif self.phase == "recovery_offset_high":
                next_phase = "recovery_offset"
            elif self.phase == "recovery_offset":
                next_phase = "recovery_realign"
            elif self.phase == "recovery_raise":
                next_phase = "recovery_realign"
            elif self.phase == "recovery_realign":
                next_phase = "lower"
            else:
                next_phase = PHASES[PHASES.index(self.phase) + 1]
            self.advance(next_phase, palm, finger_gap)

        speed = .012 if self.phase == "lift" else .016
        if self.phase == "lower" and self.release_gap_m is not None:
            speed = .008
            if self.release_z_slack_m is not None and len(self.palm_history) == 7:
                error -= .35 * (palm - self.palm_history[0])
        elif self.phase == "seat":
            speed = .004
        elif self.phase.startswith("recovery_"):
            speed = .005 if self.near_rim_recovery and self.phase == "recovery_realign" else .009
            if measured_path:
                speed = .014
        elif self.phase == "retreat" and self.low_placement_recovery:
            speed = .024
        elif self.phase in ("grasp_offset", "grasp_realign") and self.grasp_recovery_waypoints:
            speed = .009
        if self.collection_realign_assist and self.phase == "recovery_realign":
            angular *= .35
        if measured_path:
            angular *= .45 if self.phase == "recovery_realign" else .65
        pose_error = np.r_[clipped(error, speed), clipped(angular, .075)]
        update = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + .025**2 * np.eye(6), pose_error)
        action = np.r_[q + np.clip(update, -.09, .09), -1. if closed else 1.]
        return state.new_tensor(action)[None, :]
