"""Schedule and verify open-gripper corrections at grasp height."""

from collections import Counter

import numpy as np

from cup_recovery import DIRECTIONS, direction_for_light
from fill_eval_grid import CELLS, POSITIONS


class GraspRecoverySchedule:
    def __init__(self, plan, target, *, diagonal_x=False, cells=CELLS):
        if not cells or target % len(cells):
            raise ValueError("Use an equal quota for all lighting cells.")
        self.plan = plan
        self.cells = cells
        self.quota = target // len(cells)
        self.diagonal_x = diagonal_x
        self.done = Counter()
        self.attempted = Counter()

    def choose(self):
        cell = min((cell for cell in self.cells if self.done[cell] < self.quota),
                   key=lambda cell: (self.done[cell], self.attempted[cell], self.plan.random.random()))
        self.attempted[cell] += 1
        profile = self.plan.choose(light_cell=cell)
        directions = tuple(DIRECTIONS)
        name = directions[(directions.index(direction_for_light(cell)) + self.done[cell]) % len(directions)]
        band = (cell[0] + self.done[cell]) % 2 if self.diagonal_x else self.done[cell] % 2
        magnitude = self.plan.random.uniform(*([.043, .051] if band == 0 else [.055, .066]))
        offset = np.asarray(DIRECTIONS[name], dtype=float) * magnitude
        if self.diagonal_x and name.endswith("X"):
            blue, pink = (profile[POSITIONS][key] for key in ("blue_cup", "pink_cup"))
            offset[1] = np.copysign(self.plan.random.uniform(.038, .043), blue[1] - pink[1])
        return {**profile, "grasp_direction": name, "grasp_commanded_xy_m": offset.tolist()}

    def accept(self, profile):
        self.done[tuple(profile["target_cells"]["rect_light"])] += 1


def grasp_status(delta, direction, command, gap):
    if command <= 0 or gap < .072 or not .070 <= delta[2] <= .110:
        return None
    if float(delta[:2] @ direction) >= .025:
        return "offset"
    if np.linalg.norm(delta[:2]) <= .010:
        return "realigned"
    return None


class GraspRecoveryWitness:
    def __init__(self, name):
        self.direction = np.asarray(DIRECTIONS[name])
        self.events = {}
        self.offset_run = 0
        self.closed = False

    def observe(self, step, delta, command, gap):
        if command < 0:
            self.closed = True
        if self.closed or self.complete:
            return
        delta = np.asarray(delta)
        event = grasp_status(delta, self.direction, command, gap)
        self.offset_run = self.offset_run + 1 if event == "offset" else 0
        if self.offset_run == 6 and "offset" not in self.events:
            self.events["offset"] = {"step": step, "palm_minus_blue_m": delta.tolist()}
        if event == "realigned" and "offset" in self.events:
            self.events["realigned"] = {"step": step, "palm_minus_blue_m": delta.tolist()}

    @property
    def complete(self):
        return "realigned" in self.events


class SlipRecoveryWitness:
    """Record actual contact loss, opening and a sustained regrasp before stacking."""

    def __init__(self):
        self.events = {}
        self.rest_z = None
        self.low_gap_frames = 0
        self.open_frames = 0
        self.lift_frames = 0
        self.pre_slip_lift_frames = 0

    def observe(self, step, blue, command, gap):
        blue = np.asarray(blue)
        if step <= 24:
            self.rest_z = blue[2]
            return
        if self.rest_z is None:
            raise ValueError("The cup must settle before starting slip recovery observation.")
        lift = blue[2] - self.rest_z
        if "slip" not in self.events:
            if self.pre_slip_lift_frames < 12:
                self.pre_slip_lift_frames = self.pre_slip_lift_frames + 1 if lift >= .03 else 0
            if self.pre_slip_lift_frames >= 12:
                return
            if command >= 0:
                self.events.pop("contact", None)
                self.low_gap_frames = 0
                return
            if lift < .03 and .045 <= gap <= .060 and "contact" not in self.events:
                self.events["contact"] = {"step": step, "blue_m": blue.tolist(), "finger_gap_m": gap}
            if "contact" in self.events:
                displacement = np.linalg.norm(blue[:2] - self.events["contact"]["blue_m"][:2])
                self.low_gap_frames = self.low_gap_frames + 1 if gap < .040 and lift < .03 else 0
                if self.low_gap_frames >= 3 and displacement >= .010:
                    self.events["slip"] = {"step": step, "blue_m": blue.tolist(), "finger_gap_m": gap,
                                           "displacement_m": float(displacement), "first_training_step": step + 1}
            return
        if "opened_after_slip" not in self.events:
            self.open_frames = self.open_frames + 1 if command > 0 and gap >= .072 else 0
            if self.open_frames == 3:
                self.events["opened_after_slip"] = {"step": step, "finger_gap_m": gap}
        elif not self.complete:
            holding = command < 0 and .034 <= gap <= .068 and lift >= .03
            self.lift_frames = self.lift_frames + 1 if holding else 0
            if self.lift_frames == 12:
                self.events["lift_after_regrasp"] = {"step": step, "blue_m": blue.tolist(), "finger_gap_m": gap}

    @property
    def complete(self):
        return "lift_after_regrasp" in self.events


class EmptyGraspRecoveryWitness:
    """Verify an empty close, an actual reopening, and a held lift on the retry."""

    def __init__(self):
        self.events = {}
        self.rest = None
        self.empty_frames = 0
        self.open_frames = 0
        self.lift_frames = 0
        self.pre_failure_lift_frames = 0

    def observe(self, step, blue, command, gap):
        blue = np.asarray(blue)
        if step <= 24:
            self.rest = blue.copy()
            return
        if self.rest is None:
            raise ValueError("The cup must settle before observing an empty grasp.")
        lift = blue[2] - self.rest[2]
        if "empty_grasp" not in self.events:
            if self.pre_failure_lift_frames < 12:
                self.pre_failure_lift_frames = self.pre_failure_lift_frames + 1 if lift >= .03 else 0
            if self.pre_failure_lift_frames >= 12:
                return
            cup_dist = float(np.linalg.norm(blue - self.rest))
            self.empty_frames = self.empty_frames + 1 if command < 0 and gap < .005 and cup_dist <= .005 else 0
            if self.empty_frames == 6:
                self.events["empty_grasp"] = {"step": step, "blue_m": blue.tolist(), "finger_gap_m": gap,
                                             "cup_displacement_m": cup_dist, "first_training_step": step + 1}
            return
        if "opened_after_empty_grasp" not in self.events:
            self.open_frames = self.open_frames + 1 if command > 0 and gap >= .072 else 0
            if self.open_frames == 6:
                self.events["opened_after_empty_grasp"] = {"step": step, "finger_gap_m": gap}
        elif not self.complete:
            holding = command < 0 and .034 <= gap <= .068 and lift >= .03
            self.lift_frames = self.lift_frames + 1 if holding else 0
            if self.lift_frames == 12:
                self.events["lift_after_regrasp"] = {"step": step, "blue_m": blue.tolist(), "finger_gap_m": gap}

    @property
    def complete(self):
        return "lift_after_regrasp" in self.events
