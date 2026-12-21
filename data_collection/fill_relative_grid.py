"""Plan and measure the public-eval grid of pink-minus-blue displacement."""

from collections import Counter
from itertools import product
from math import hypot

from fill_eval_grid import BOUNDS, CELLS, CUPS, LIGHT, POSITIONS, cell_point, cells_for, starts_from_dataset


RELATIVE_BOUNDS = ((0.0, 0.40), (-0.20, 0.20))


def displacement(factors):
    blue, pink = (factors[POSITIONS][cup] for cup in CUPS)
    return tuple(pink[i] - blue[i] for i in (0, 1))


def relative_cell(factors):
    values = displacement(factors)
    if any(not lo <= value <= hi for value, (lo, hi) in zip(values, RELATIVE_BOUNDS, strict=True)):
        return None
    return tuple(min(4, 1 + int(4 * (value - lo) / (hi - lo)))
                 for value, (lo, hi) in zip(values, RELATIVE_BOUNDS, strict=True))


def pair_cell(factors):
    cells = cells_for(factors)
    pair = tuple(cells[cup] for cup in CUPS)
    return pair if all(pair) else None


def coverage_report(starts):
    relative = Counter(relative_cell(start) for start in starts)
    pairs = Counter(pair_cell(start) for start in starts)
    lights = Counter(cells_for(start)["rect_light"] for start in starts)
    return {
        "episodes": len(starts),
        "relative_bounds_m": RELATIVE_BOUNDS,
        "relative_covered": sum(cell in relative for cell in CELLS),
        "relative_counts": {f"{i},{j}": relative[i,j] for i,j in CELLS},
        "relative_missing": [cell for cell in CELLS if cell not in relative],
        "relative_outside": relative[None],
        "paired_covered": sum(pair is not None for pair in pairs),
        "paired_counts": {f"{a},{b}|{c},{d}": count
                          for ((a,b),(c,d)),count in sorted((p,n) for p,n in pairs.items() if p is not None)},
        "paired_outside": pairs[None],
        "light_covered": sum(cell in lights for cell in CELLS),
        "light_counts": {f"{i},{j}": lights[i,j] for i,j in CELLS},
        "light_below_two": [cell for cell in CELLS if lights[cell] < 2],
    }


def candidate_profiles(cell):
    # Leave room for both cups to settle inside the eval rectangle.
    margin = 0.009
    starts = []
    for i, j in product((0.12, 0.34, 0.57, 0.81, 0.91), repeat=2):
        dx, dy = (lo + 0.10 * (index - 1 + fraction)
                  for (lo, _), index, fraction in zip(RELATIVE_BOUNDS, cell, (i, j), strict=True))
        spacing = hypot(dx, dy)
        if spacing < 0.114:
            continue
        ranges = []
        for axis, delta in enumerate((dx, dy)):
            blue_lo, blue_hi = BOUNDS["blue_cup"][axis]
            pink_lo, pink_hi = BOUNDS["pink_cup"][axis]
            lo = max(blue_lo, pink_lo - delta) + margin
            hi = min(blue_hi, pink_hi - delta) - margin
            if lo > hi:
                break
            ranges.append((lo, hi))
        if len(ranges) != 2:
            continue
        for x_frac, y_frac in product((0.18, 0.5, 0.82), repeat=2):
            blue = tuple(round(lo + fraction * (hi - lo), 5)
                         for (lo, hi), fraction in zip(ranges, (x_frac, y_frac), strict=True))
            pink = round(blue[0] + dx, 5), round(blue[1] + dy, 5)
            profile = {POSITIONS: dict(zip(CUPS, (blue, pink), strict=True)),
                       LIGHT: {"rect_light": cell_point("rect_light", (2, 3))}}
            if relative_cell(profile) != cell:
                continue
            profile["target_cells"] = {**cells_for(profile), "relative": cell}
            # Shorter moves and a blue reset closer to known reliable grasps take priority.
            cost = 3 * spacing + 2.2 * abs(blue[0] - 8.95) + 2.7 * abs(blue[1] - 6.46)
            starts.append((cost, profile))
    return sorted(starts, key=lambda item: item[0])


class RelativeGridFill:
    def __init__(self, dataset):
        starts = starts_from_dataset(dataset)
        self.relative = Counter(relative_cell(start) for start in starts)
        self.pairs = Counter(pair_cell(start) for start in starts)
        self.lights = Counter(cells_for(start)["rect_light"] for start in starts)
        self.light_tries = Counter()
        self.failures = Counter()
        self.pair_tries = Counter()
        self.used = set()
        self.candidates = {cell: candidate_profiles(cell) for cell in CELLS if not self.relative[cell]}

    def choose(self):
        # Give each missing cell a first try before revisiting any failure.
        for cell in sorted(self.candidates, key=lambda item: (self.failures[item], item)):
            if self.relative[cell] or self.failures[cell] >= 3:
                continue
            candidates = []
            for cost, profile in self.candidates[cell]:
                coords = tuple(profile[POSITIONS][cup] for cup in CUPS)
                if coords in self.used:
                    continue
                key = cell, pair_cell(profile)
                score = cost + 0.40 * self.pair_tries[key] + 0.008 * self.pairs[key[1]]
                candidates.append((score, profile, coords, key))
            if candidates:
                _, profile, coords, key = min(candidates, key=lambda item: item[0])
                self.used.add(coords)
                self.pair_tries[key] += 1
                light = min(CELLS, key=lambda item: (self.lights[item], self.light_tries[item], item))
                self.light_tries[light] += 1
                return {**profile, LIGHT: {"rect_light": cell_point("rect_light", light)},
                        "target_cells": {**profile["target_cells"], "rect_light": light}}
        return None

    def feedback(self, profile, accepted, saved_start):
        target = profile["target_cells"]["relative"]
        if accepted:
            self.relative[relative_cell(saved_start)] += 1
            self.pairs[pair_cell(saved_start)] += 1
            self.lights[cells_for(saved_start)["rect_light"]] += 1
        if not accepted or relative_cell(saved_start) != target:
            self.failures[target] += 1


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print(json.dumps(coverage_report(starts_from_dataset(args.dataset.resolve(strict=True))), indent=2))
