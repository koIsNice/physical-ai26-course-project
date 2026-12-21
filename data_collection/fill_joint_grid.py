"""Schedule prescribed relative-position and lighting combinations."""

import argparse
from collections import Counter
import csv
import json
from math import dist
from pathlib import Path

from fill_eval_grid import CUPS, LIGHT, POSITIONS, cells_for
from fill_relative_grid import relative_cell


def joint_cell(factors):
    cells = cells_for(factors)
    return relative_cell(factors), cells["rect_light"]


def cup_distance(start, other):
    return max(dist(start[POSITIONS][cup][:2], other[POSITIONS][cup][:2]) for cup in CUPS)


class JointGridFill:
    def __init__(self, path):
        work = json.loads(Path(path).read_text(encoding="utf-8"))
        self.profiles = iter(work["profiles"])
        self.quota = {profile["priority"]: profile["quota"] for profile in work["profiles"]}
        self.recorded = Counter()
        self.reserved = work["reserved"]

    def choose(self):
        return next((profile for profile in self.profiles
                     if self.recorded[profile["priority"]] < self.quota[profile["priority"]]), None)

    def permits_save(self, profile, start):
        distance_bin = profile.get("blue_tcp_range_m")
        in_distance_bin = True
        if start is not None and distance_bin is not None:
            lower, upper = distance_bin
            radius = dist(start[POSITIONS]["blue_cup"][:2], profile["reset_tcp_xy_m"])
            in_distance_bin = lower <= radius < upper
        return (start is not None
                and in_distance_bin
                and joint_cell(start) == joint_cell(profile)
                and all(cells_for(start)[cup] is not None for cup in CUPS)
                and min(cup_distance(start, held) for held in self.reserved) > .012)

    def feedback(self, profile, accepted, saved_start):
        if accepted:
            if not self.permits_save(profile, saved_start):
                raise ValueError("Accepted joint-grid example is outside its target.")
            self.recorded[profile["priority"]] += 1


def prepare(plan, root, first, last):
    from verify_v7_students import fixed_cases, read_log

    archive = root / "outputs/goal-act-hansliao-org-v18m-80k-b045c25a-80000-steps"
    reserved = [row["factors"] for row in fixed_cases().values()]
    reserved.extend(row["factors"] for seed in (77241, 62431)
                    for row in read_log(archive / f"public-{seed}-rollouts.jsonl")[1:])
    with plan.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if first <= int(row["priority"]) <= last]
    profiles = []
    for variant in ("A", "B"):
        for row in rows:
            priority = int(row["priority"])
            profile = {
                "priority": priority, "variant": variant, "quota": 2 if priority <= 11 else 1,
                "stage": row["stage"], "target_case": row["target_case"],
                POSITIONS: {cup: [float(row[f"start_{variant}_{cup.removesuffix('_cup')}_{axis}_m"]) for axis in ("x", "y")]
                            for cup in CUPS},
                LIGHT: {"rect_light": [float(row["intensity_target"]), float(row["kelvin_target"])]},
            }
            relative = int(row["dx_bin"]), int(row["dy_bin"])
            light = int(row["intensity_bin"]), int(row["kelvin_bin"])
            if (joint_cell(profile) != (relative, light)
                    or min(cup_distance(profile, held) for held in reserved) <= .012):
                raise ValueError(f"Invalid planned start for priority {priority}.")
            profile["target_cells"] = {**cells_for(profile), "relative": relative}
            profiles.append(profile)
    return {"profiles": profiles, "reserved": reserved}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    work = prepare(args.plan, root, args.first, args.last)
    if not work["profiles"]:
        raise ValueError("No target profiles selected.")
    args.output.write_text(json.dumps(work, indent=2) + "\n", encoding="utf-8")
