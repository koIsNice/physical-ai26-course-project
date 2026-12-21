"""Collect deliberate, physically verified placement corrections from the vision teacher."""

from collections import Counter

import numpy as np

from fill_eval_grid import CELLS


DIRECTIONS = {"+X": (1, 0), "-X": (-1, 0), "+Y": (0, 1), "-Y": (0, -1)}
MIN_PROJECTED_ERROR_M = .024
MIN_VERTICAL_DESCENT_M = .020
RECOVERY_Z_M = (.107, .171)
LOW_TRANSIT_GAP_M = .135  # Move laterally 3.5 cm above the upper seating height.
NEAR_RIM_GAP_M = .110
NEAR_RIM_Z_RANGE_M = (.098, .125)
NEAR_SEAT_GAP_M = .099
NEAR_SEAT_RETREAT_HEIGHT_M = .112
SEATED_PRE_RELEASE_FRAMES = 8


def correct_collection_seating(policy, palm, blue, pink, nominal_pink_z, *, adjust_height=True):
    """Adjust the collection teacher using the held cup's measured offset."""
    offset = blue[:2] - palm[:2]
    correction = pink[:2] - policy.pink + policy.grasp_offset - offset - policy.place_xy_bias_m
    policy.rim_xy_bias_m += np.clip(correction - policy.rim_xy_bias_m, -.0008, .0008)
    if adjust_height:
        measured_height = palm[2] - blue[2] + pink[2] - nominal_pink_z
        measured_height = np.clip(measured_height, .065, .110)
        policy.grasp_height_m += float(np.clip(measured_height - policy.grasp_height_m, -.0006, .0006))


def settled_seating(pair, previous, finger_gap, *, xy_tolerance_m=.010):
    """Check a held cup with small relative motion in the seating position."""
    if previous is None or not .035 <= finger_gap <= .065:
        return False
    motion = pair - previous
    return bool(np.abs(pair[:2]).max() <= xy_tolerance_m and .089 <= pair[2] <= .098
                and np.linalg.norm(motion[:2]) <= .00055 and abs(motion[2]) <= .00055)


def near_rim_offset_ready(gap_m, step_change_m, *, near_seat=False):
    lo, hi = (.094, .104) if near_seat else (.108, .118)
    return lo <= gap_m <= hi and abs(step_change_m) <= .00055


class NearRimHeightControl:
    """Hold measured cup-root clearance while collecting low-placement corrections."""

    def __init__(self, initial_bias_m=0., *, near_seat=False, integral_gain=.07, velocity_damping=0.):
        if not 0. <= initial_bias_m <= .025:
            raise ValueError("Initial height compensation must be between 0 and 2.5 cm.")
        if not 0. < integral_gain <= .07 or not 0. <= velocity_damping <= 6.:
            raise ValueError("Height-controller gains are outside the supported collection range.")
        self.bias_m = float(initial_bias_m)
        self.integral_m = self.bias_m
        self.previous_m = None
        self.near_seat = near_seat
        self.integral_gain = integral_gain
        self.velocity_damping = velocity_damping

    def update(self, gap_m):
        # Leave the nominal descent alone above this band to avoid winding up the controller.
        step_change_m = 0. if self.previous_m is None else gap_m - self.previous_m
        if gap_m <= .145:
            target = NEAR_SEAT_GAP_M if self.near_seat else .114
            self.integral_m = float(np.clip(self.integral_m + self.integral_gain * (target - gap_m), -.008, .030))
        self.bias_m = float(np.clip(self.integral_m - self.velocity_damping * step_change_m, -.008, .030))
        self.previous_m = gap_m
        return self.bias_m, near_rim_offset_ready(gap_m, step_change_m, near_seat=self.near_seat)


def direction_for_light(cell):
    return tuple(DIRECTIONS)[(cell[0] - cell[1]) % len(DIRECTIONS)]


class RecoverySchedule:
    def __init__(self, plan, *, low=False):
        self.plan = plan
        self.low = low
        self.cells = ((1, 1), (2, 1), (4, 2), (4, 1)) if low else CELLS
        self.done = set()
        self.attempted = Counter()

    def choose(self):
        cell = min((cell for cell in self.cells if cell not in self.done),
                   key=lambda cell: (self.attempted[cell], self.plan.random.random()))
        self.attempted[cell] += 1
        name = direction_for_light(cell)
        if not self.low:
            profile = self.plan.choose(light_cell=cell)
            offset = np.asarray(DIRECTIONS[name]) * self.plan.random.uniform(.041, .046)
        else:
            bounds = (.076, .090) if name in ("+X", "-Y") else (.121, .136)
            offset = np.asarray(DIRECTIONS[name]) * self.plan.random.uniform(*bounds)

            def reachable(profile):
                pink = np.array(profile["object_position"]["pink_cup"][:2]) + offset
                return bool(np.all([8.86, 6.37] <= pink) and np.all(pink <= [9.25, 6.61]))

            profile = self.plan.choose(light_cell=cell, eligible=reachable)
        return {**profile, "recovery_direction": name, "recovery_commanded_xy_m": offset.tolist()}


def measured_recovery(phase, pair, direction, carry_height, command, finger_gap):
    if command >= 0 or not .035 <= finger_gap <= .067:
        return None
    if not RECOVERY_Z_M[0] <= pair[2] <= RECOVERY_Z_M[1]:
        return None
    if phase in ("recovery_offset", "recovery_realign"):
        if (float(pair[:2] @ direction) >= MIN_PROJECTED_ERROR_M
                and carry_height - pair[2] >= MIN_VERTICAL_DESCENT_M):
            return "offset"
    if phase in ("recovery_realign", "lower"):
        if np.abs(pair[:2]).max() <= .020:
            return "realigned"
    return None


def low_recovery_transition(phase, pair, target_offset, finger_gap, witness):
    if not .035 <= finger_gap <= .065 or witness.interrupted:
        return None
    if phase == "recovery_offset":
        if "offset" in witness.events:
            return "recovery_realign" if witness.near_rim and not witness.near_seat else "recovery_raise"
        return None
    if witness.near_seat and phase == "recovery_raise":
        return "recovery_realign" if "clearance_recovered" in witness.events else None
    if witness.near_rim and phase == "recovery_realign":
        return "lower" if witness.complete else None
    if pair[2] < LOW_TRANSIT_GAP_M:
        return None
    if phase == "recovery_offset_high" and np.linalg.norm(pair[:2] - target_offset) <= .018:
        return "recovery_offset"
    if phase == "recovery_raise":
        return "recovery_realign"
    if phase == "recovery_realign" and np.abs(pair[:2]).max() <= .018:
        return "lower"
    return None


class RecoveryWitness:
    def __init__(self, name, *, low=False, near_rim=False, near_seat=False):
        if near_rim and not low:
            raise ValueError("Near-rim recovery requires the low placement collector.")
        if near_seat and not near_rim:
            raise ValueError("Near-seat recovery requires a near-rim witness.")
        self.direction = np.array(DIRECTIONS[name])
        self.low = low
        self.near_rim = near_rim
        self.near_seat = near_seat
        self.minimum_offset = .05 if name in ("+X", "-Y") else .10
        self.carry_height = None
        self.offset_streak = 0
        self.interrupted = False
        self.latest_pair = None
        self.events = {}

    def observe(self, step, phase, pair, command, finger_gap, *, offset_ready=True):
        pair = np.asarray(pair)
        if self.low:
            self.latest_pair = pair.tolist()
            if "offset" in self.events and not self.complete:
                lo, hi = (.090, .125) if self.near_seat else NEAR_RIM_Z_RANGE_M
                if (command >= 0 or not .035 <= finger_gap <= .065
                        or (self.near_rim and not lo <= pair[2] <= hi)):
                    self.interrupted = True
            if self.interrupted or command >= 0 or not .035 <= finger_gap <= .065:
                self.offset_streak = 0
                return
            if self.carry_height is None and phase == "recovery_offset_high":
                self.carry_height = float(pair[2])
            if self.near_rim:
                lo, hi = (.094, .104) if self.near_seat else (.102, .118)
                displaced = (offset_ready and phase == "recovery_offset" and lo <= pair[2] <= hi
                             and .017 <= pair[:2] @ self.direction <= .038
                             and np.linalg.norm(pair[:2]) <= .045)
                self.offset_streak = self.offset_streak + 1 if displaced else 0
                if self.offset_streak >= 6 and "offset" not in self.events:
                    self.events["offset"] = {"step": step, "phase": phase, "blue_minus_pink_m": pair.tolist()}
                if (self.near_seat and "offset" in self.events and phase == "recovery_raise"
                        and pair[2] >= NEAR_SEAT_RETREAT_HEIGHT_M and "clearance_recovered" not in self.events):
                    self.events["clearance_recovered"] = {"step": step, "phase": phase, "blue_minus_pink_m": pair.tolist()}
                clearance = not self.near_seat or ("clearance_recovered" in self.events and pair[2] >= .106)
                if ("offset" in self.events and not self.complete and phase == "recovery_realign"
                        and clearance and np.abs(pair[:2]).max() <= .010):
                    self.events["realigned"] = {"step": step, "phase": phase, "blue_minus_pink_m": pair.tolist()}
                return
            biased = phase in ("recovery_offset", "recovery_raise") and .105 <= pair[2] <= .12 and pair[:2] @ self.direction >= self.minimum_offset
            self.offset_streak = self.offset_streak + 1 if biased else 0
            if self.offset_streak >= 6 and "offset" not in self.events:
                self.events["offset"] = {"step": step, "phase": phase, "blue_minus_pink_m": pair.tolist()}
            if ("offset" in self.events and not self.complete and phase in ("lower", "seat")
                    and .08 <= pair[2] <= .12 and np.abs(pair[:2]).max() <= .02):
                self.events["realigned"] = {"step": step, "phase": phase, "blue_minus_pink_m": pair.tolist()}
            return
        if self.carry_height is None:
            if phase == "recovery_offset":
                self.carry_height = float(pair[2])
            return
        event = measured_recovery(phase, pair, self.direction, self.carry_height, command, finger_gap)
        if event == "offset" and "offset" not in self.events:
            self.events[event] = {"step": step, "phase": phase, "blue_minus_pink_m": pair.tolist()}
        if event == "realigned" and "offset" in self.events and "realigned" not in self.events:
            self.events[event] = {"step": step, "phase": phase, "blue_minus_pink_m": pair.tolist()}

    @property
    def complete(self):
        return "realigned" in self.events
