"""Plan the 30 additional v6 demonstrations and keep benchmark starts separate."""

import json
from collections import Counter
from itertools import product
from math import dist
from pathlib import Path

from fill_eval_grid import BOUNDS, CELLS, CUPS, LIGHT, POSITIONS, cell_point, cells_for, starts_from_dataset
from fill_relative_grid import candidate_profiles, pair_cell, relative_cell


BENCHMARK = Path(__file__).resolve().parent / "outputs/relative4/benchmark/act-h25/rollouts.jsonl"
PRIORITY = ((4, 1), (4, 2), (4, 3), (4, 4), (3, 1), (3, 2))
NEARBY = ("original-2", "high-light-low-kelvin")
HELDOUT_MARGIN_M = 0.012


def cups_xy(profile):
    return tuple(tuple(profile[POSITIONS][cup][:2]) for cup in CUPS)


def max_cup_distance(a, b):
    return max(dist(x, y) for x, y in zip(a, b, strict=True))


def benchmark_starts():
    rows = [json.loads(line) for line in BENCHMARK.read_text(encoding="utf-8").splitlines()[1:]]
    return {row["scenario"]: row["factors"] for row in rows}


def neighborhood_profiles(reference):
    center = cups_xy(reference)
    candidates = []
    offsets = (-0.025, -0.015, 0, 0.015, 0.025)
    for changes in product(offsets, repeat=4):
        positions = tuple(tuple(round(value + change, 5) for value, change in zip(cup, changes[i*2:i*2+2], strict=True))
                          for i, cup in enumerate(center))
        gap = dist(*positions)
        if gap < 0.114 or gap > 0.27 or max_cup_distance(positions, center) > 0.034:
            continue
        valid = all(lo + 0.009 <= x <= hi - 0.009
                    for cup, xy in zip(CUPS, positions, strict=True)
                    for x, (lo, hi) in zip(xy, BOUNDS[cup], strict=True))
        if valid:
            profile = {POSITIONS: dict(zip(CUPS, positions, strict=True)), LIGHT: reference[LIGHT]}
            score = max_cup_distance(positions, center) + 0.3 * gap
            candidates.append((score, profile))
    return sorted(candidates, key=lambda item: item[0])


class V6QuotaFill:
    def __init__(self, dataset):
        starts = starts_from_dataset(dataset)
        counts = Counter(relative_cell(row) for row in starts)
        rare = sorted(cell for cell in CELLS if counts[cell] == 1 and cell not in PRIORITY)
        if len(rare) != 6 or any(counts[cell] != 1 for cell in PRIORITY):
            raise ValueError("This 30-episode quota requires the verified v5 dataset.")
        self.starts = benchmark_starts()
        self.heldout = [cups_xy(row) for row in self.starts.values()]
        self.seen = [cups_xy(row) for row in starts]
        self.lights = Counter(cells_for(row)["rect_light"] for row in starts)
        self.pairs = Counter(pair_cell(row) for row in starts)
        self.quota = {cell: 2 for cell in (*PRIORITY, *rare)} | {name: 3 for name in NEARBY}
        self.candidates = {key: (neighborhood_profiles(self.starts[key]) if isinstance(key, str)
                                 else candidate_profiles(key)) for key in self.quota}
        self.accepted = Counter()
        self.failures = Counter()
        self.tries = Counter()
        self.used = set()

    def matches(self, key, factors):
        if factors is None or not all(cells_for(factors).values()):
            return False
        positions = cups_xy(factors)
        if any(max_cup_distance(positions, test) <= HELDOUT_MARGIN_M for test in self.heldout):
            return False
        if isinstance(key, str):
            return max_cup_distance(positions, cups_xy(self.starts[key])) <= 0.040
        return relative_cell(factors) == key

    def profile_for(self, key, *, keyboard=False):
        reference = self.starts.get(key)
        ranked = []
        for cost, profile in self.candidates[key]:
            positions = cups_xy(profile)
            if positions in self.used or not self.matches(key, profile):
                continue
            nearest = min(max_cup_distance(positions, old) for old in self.seen)
            if nearest < 0.014:
                continue
            pair = pair_cell(profile)
            # Use different absolute pairings and keep useful position variation within each target.
            score = cost + 0.025 * self.pairs[pair] + 0.24 * self.tries[key, pair] - 0.45 * min(nearest, 0.07)
            if keyboard:
                blue, pink = positions
                score += 2.8 * abs(blue[0] - 8.88) + 1.0 * abs(blue[1] - 6.46) + 0.8 * abs(pink[1] - 6.48)
            ranked.append((score, profile, positions, pair))
        if not ranked:
            return None
        _, profile, positions, pair = min(ranked, key=lambda entry: entry[0])
        self.tries[key, pair] += 1
        self.used.add(positions)
        light = (cells_for(reference)["rect_light"] if reference else min(CELLS, key=lambda cell: (self.lights[cell], cell)))
        profile = {**profile, LIGHT: {"rect_light": cell_point("rect_light", light)},
                   "quota_key": key if isinstance(key, str) else ",".join(map(str, key))}
        profile["target_cells"] = {**cells_for(profile), "relative": relative_cell(profile)}
        return profile

    @staticmethod
    def key_for(profile):
        key = profile["quota_key"]
        return tuple(map(int, key.split(","))) if "," in key else key

    def choose(self):
        order = sorted(self.quota, key=lambda key: (self.failures[key], self.accepted[key], list(self.quota).index(key)))
        for key in order:
            if self.accepted[key] < self.quota[key] and self.failures[key] < 3:
                profile = self.profile_for(key)
                if profile is not None:
                    return profile
        return None

    def permits_save(self, profile, factors):
        return self.matches(self.key_for(profile), factors)

    def feedback(self, profile, accepted, saved_start):
        key = self.key_for(profile)
        if accepted:
            self.accepted[key] += 1
            self.seen.append(cups_xy(saved_start))
            self.pairs[pair_cell(saved_start)] += 1
            self.lights[cells_for(saved_start)["rect_light"]] += 1
            self.failures[key] = 0
        else:
            self.failures[key] += 1


def resume_plan(dataset, attempts_path, keyboard_directory):
    plan = V6QuotaFill(dataset)
    lines = attempts_path.read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        try:
            attempt = json.loads(line)
        except json.JSONDecodeError:
            continue  # The live recorder may not have flushed its last line.
        profile = attempt["profile"]
        plan.used.add(cups_xy(profile))
        plan.tries[plan.key_for(profile), pair_cell(profile)] += 1
        plan.feedback(profile, attempt["accepted"], attempt["first_frame_factors"])
    for path in sorted(keyboard_directory.glob("kb-*.profile.json")):
        profile = json.loads(path.read_text(encoding="utf-8-sig"))
        plan.used.add(cups_xy(profile))
        audit = path.with_name(path.name.replace(".profile.json", ".verification.json"))
        if audit.exists():
            report = json.loads(audit.read_text(encoding="utf-8"))
            if not plan.permits_save(profile, report["start"]):
                raise ValueError(f"Verified episode misses its collection quota: {audit}")
            plan.feedback(profile, True, report["start"])
    return plan


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("state_machine_attempts", type=Path)
    parser.add_argument("keyboard_directory", type=Path)
    parser.add_argument("--keyboard-profile", type=Path)
    parser.add_argument("--quota-key", help="Choose a particular pending target for keyboard collection.")
    args = parser.parse_args()
    plan = resume_plan(args.dataset, args.state_machine_attempts, args.keyboard_directory)
    pending = {key: total - plan.accepted[key] for key, total in plan.quota.items() if total > plan.accepted[key]}
    print("Accepted", sum(plan.accepted.values()), "/ 30. Pending:", pending)
    if args.keyboard_profile:
        selection = {"quota_key": args.quota_key} if args.quota_key else None
        key = plan.key_for(selection) if selection else next(iter(pending), None)
        if key not in pending:
            raise ValueError(f"No outstanding quota for {key}.")
        profile = plan.profile_for(key, keyboard=True)
        if profile is None:
            raise ValueError(f"No distinct keyboard reset remains for {key}.")
        with args.keyboard_profile.open("x", encoding="utf-8") as output:
            json.dump(profile, output, indent=2)
        print(profile)
