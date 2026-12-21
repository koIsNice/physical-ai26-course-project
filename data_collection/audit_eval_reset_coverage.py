"""Estimate how much public reset probability falls in observed dataset cells."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from fill_eval_grid import BOUNDS, CELLS, CUPS, cells_for, starts_from_dataset
from fill_relative_grid import RELATIVE_BOUNDS, relative_cell


def weights(draws=500_000, seed=2077001):
    generator = np.random.default_rng(seed)
    cups = [generator.uniform(*np.asarray(BOUNDS[cup]).T, size=(draws, 2)) for cup in CUPS]
    relative = cups[1] - cups[0]
    accepted = np.linalg.norm(relative, axis=1) >= .11
    lo, hi = np.asarray(RELATIVE_BOUNDS).T
    cell = np.clip(np.floor((relative[accepted] - lo) / (hi - lo) * 4).astype(int), 0, 3)
    mass = np.bincount(cell[:, 0] * 4 + cell[:, 1], minlength=16) / int(accepted.sum())
    probabilities = {(relative, light): mass[i] / len(CELLS) for i, relative in enumerate(CELLS) for light in CELLS}
    return {"draws": draws, "accepted": int(accepted.sum()), "min_separation_m": .11,
            "relative_mass": dict(zip(map(str, CELLS), mass, strict=True))}, probabilities


def audit(dataset):
    settings, probabilities = weights()
    starts = starts_from_dataset(dataset)
    indices = json.loads((dataset / "meta/grasp-training-indices.json").read_text(encoding="utf-8-sig"))
    groups = {"all": starts, "grasp_recoveries": [], "placement_recoveries": []}
    for witness in indices["witnesses"]:
        type_ = ("grasp_recoveries" if witness["source"] == "cup-stacking-v9-grasp-135" else "placement_recoveries")
        groups[type_].append(starts[indices["base_episodes"] + witness["episode"]])

    report = {}
    cells_by_weight = sorted(probabilities, key=lambda key: -probabilities[key])
    for group, episodes in groups.items():
        counts = Counter((relative_cell(row), cells_for(row)["rect_light"]) for row in episodes)
        report[group] = {
            "episodes": len(episodes),
            "count_coverage": sum(cell in probabilities for cell in counts),
            "eval_prob_with_at_least_one": sum(p for cell, p in probabilities.items() if counts[cell] >= 1),
            "eval_prob_with_at_least_two": sum(p for cell, p in probabilities.items() if counts[cell] >= 2),
            "largest_missing": [{"relative": r, "light": l, "probability": probabilities[r, l]}
                                for r, l in cells_by_weight if counts[r, l] == 0][:16],
        }
    return {"dataset": dataset.name, **settings, "groups": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = audit(args.dataset)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
