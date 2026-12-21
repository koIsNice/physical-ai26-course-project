"""Select candidate starts for the uncovered public-eval 4 x 4 cells."""

from collections import Counter
from itertools import product
from math import dist
from pathlib import Path

import pyarrow.parquet as pq


BOUNDS = {"blue_cup": ((8.80, 9.00), (6.38, 6.58)),
          "pink_cup": ((9.00, 9.20), (6.38, 6.58)),
          "rect_light": ((2500.0, 8000.0), (3000.0, 6500.0))}
CUPS = ("blue_cup", "pink_cup")
AXES = (*CUPS, "rect_light")
CELLS = tuple(product(range(1, 5), repeat=2))
POSITIONS = "object_position"
LIGHT = "lighting"


def starts_from_dataset(path):
    columns = {axis: f"{POSITIONS if axis in CUPS else LIGHT}.{axis}" for axis in AXES}
    rows = pq.read_table(Path(path) / "data", columns=list(columns.values()),
                         filters=[("frame_index", "=", 0)]).to_pylist()
    return [{POSITIONS: {cup: row[columns[cup]] for cup in CUPS},
             LIGHT: {"rect_light": row[columns["rect_light"]]}} for row in rows]


def cell_for(axis, values):
    indices = []
    for value, (lo, hi) in zip(values[:2], BOUNDS[axis], strict=True):
        if not lo <= value <= hi:
            return None
        indices.append(min(4, 1 + int(4 * (value - lo) / (hi - lo))))
    return tuple(indices)


def cells_for(factors):
    return {axis: cell_for(axis, factors[POSITIONS if axis in CUPS else LIGHT][axis]) for axis in AXES}


def cell_point(axis, cell, fraction=(0.5, 0.5)):
    return tuple(round(lo + (hi - lo) * (i - 1 + f) / 4, 5)
                 for i, f, (lo, hi) in zip(cell, fraction, BOUNDS[axis], strict=True))


def apply_profile(terms, cfg, profile, reset_objects_apart, randomize_light):
    pose = next(term for term in terms if getattr(term, "func", None) is reset_objects_apart)
    for cup, xy in profile[POSITIONS].items():
        original = getattr(cfg.scene, cup).init_state.pos
        for i, axis in enumerate(("x", "y")):
            pose.params["pose_ranges"][cup][axis] = (xy[i] - original[i],) * 2
    light = next(term for term in terms if getattr(term, "func", None) is randomize_light
                 or isinstance(getattr(term, "func", None), randomize_light))
    intensity, kelvin = profile[LIGHT]["rect_light"]
    light.params["intensity_range"] = (intensity, intensity)
    light.params["color_temperature_range"] = (kelvin, kelvin)


class GridFill:
    # Prefer a close starting separation and a known grasp when filling just the lighting axis.
    known_grasp = ((8.96130, 6.47101), (9.11963, 6.45387))

    def __init__(self, dataset):
        self.coverage = {axis: Counter() for axis in AXES}
        self.failures = Counter()
        self.pair_failures = Counter()
        self.used = set()
        for factors in starts_from_dataset(dataset):
            self.add(factors)

    def add(self, factors):
        for axis, cell in cells_for(factors).items():
            if cell is not None:
                self.coverage[axis][cell] += 1

    def missing(self):
        return {axis: [cell for cell in CELLS if not self.coverage[axis][cell]] for axis in AXES}

    def choose(self):
        missing = self.missing()
        active = {axis: {cell for cell in missing[axis] if self.failures[axis, cell] < 3} for axis in CUPS}
        light = missing["rect_light"][0] if missing["rect_light"] else (2, 3)
        if not any(active.values()) and not missing["rect_light"]:
            return None
        candidates = []
        for blue_cell, pink_cell in product(CELLS, repeat=2):
            needed = sum(cell in active[axis] for axis, cell in zip(CUPS, (blue_cell, pink_cell), strict=True))
            if not needed and any(active.values()):
                continue
            for variant, fraction in enumerate(((0.50, 0.50), (0.67, 0.35), (0.35, 0.64))):
                if (blue_cell, pink_cell, variant) in self.used:
                    continue
                blue = cell_point("blue_cup", blue_cell, fraction)
                pink = cell_point("pink_cup", pink_cell, (0.5, 0.5) if variant == 0 else fraction[::-1])
                spacing = dist(blue, pink)
                if spacing < 0.113:
                    continue
                score = (10 * needed - 28 * max(0.0, spacing - 0.20) - 4 * self.pair_failures[blue_cell, pink_cell]
                         - 0.4 * variant - 0.65 * (self.failures["blue_cup", blue_cell] + self.failures["pink_cup", pink_cell]))
                candidates.append((score, blue_cell, pink_cell, variant, blue, pink))
        if not any(active.values()) and missing["rect_light"]:
            blue, pink = self.known_grasp
            pair = (cell_for("blue_cup", blue), cell_for("pink_cup", pink))
            if not self.pair_failures[pair]:
                candidates.append((20.0, *pair, -1, blue, pink))
        if not candidates:
            return None
        _, blue_cell, pink_cell, variant, blue, pink = max(candidates)
        self.used.add((blue_cell, pink_cell, variant))
        return {POSITIONS: {"blue_cup": blue, "pink_cup": pink},
                LIGHT: {"rect_light": cell_point("rect_light", light)},
                "target_cells": {"blue_cup": blue_cell, "pink_cup": pink_cell, "rect_light": light}}

    def feedback(self, profile, accepted, saved_start):
        if accepted:
            self.add(saved_start)
        else:
            targets = profile["target_cells"]
            pair = tuple(targets[cup] for cup in CUPS)
            self.pair_failures[pair] += 1
            for cup, cell in zip(CUPS, pair, strict=True):
                self.failures[cup, cell] += 1
