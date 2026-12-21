"""Summarize a dry-run batch and compare its eval coverage with recorded demos."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics

import pyarrow.parquet as pq

from audit_grasp import DATASET


AXES = {
    "blue_cup": ("object_position", (8.90, 6.48)),
    "pink_cup": ("object_position", (9.10, 6.48)),
    "rect_light": ("lighting", (5250.0, 4750.0)),
}
CELLS = ("LL", "LH", "HL", "HH")


def bin_start(factors, asset):
    group, cutoffs = AXES[asset]
    return "".join("L" if coordinate < cutoff else "H"
                   for coordinate, cutoff in zip(factors[group][asset][:2], cutoffs, strict=True))


def demo_starts():
    fields = {asset: f"{group}.{asset}" for asset, (group, _) in AXES.items()}
    rows = pq.read_table(DATASET / "data", columns=list(fields.values()), filters=[("frame_index", "=", 0)])
    for row in rows.to_pylist():
        yield {group: {asset: row[fields[asset]] for asset, (axis_group, _) in AXES.items() if axis_group == group}
               for group in ("object_position", "lighting")}


def summarize(path):
    header, *attempts = [json.loads(line) for line in (path / "attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    if [attempt["attempt"] for attempt in attempts] != list(range(1, header["attempts"] + 1)) or header["record"]:
        raise ValueError("Expected a complete dry run with one row per attempt.")

    with (path / "vram.csv").open(encoding="utf-8") as stream:
        samples = [(row[0].strip(), int(row[2]), int(row[3])) for row in csv.reader(stream)
                   if len(row) == 4 and row[2].strip().isdigit() and row[3].strip().isdigit()]
    if not samples:
        raise ValueError("No complete NVIDIA VRAM samples.")
    peak_time, peak_used, peak_total = max(samples, key=lambda sample: sample[1])
    runtime = json.loads((path / "runtime.json").read_text(encoding="utf-8-sig"))

    demos = list(demo_starts())
    counts = {}
    for asset in AXES:
        verified = Counter(bin_start(start, asset) for start in demos)
        tried = Counter(bin_start(attempt["start"], asset) for attempt in attempts)
        passed = Counter(bin_start(attempt["start"], asset) for attempt in attempts if attempt["accepted"])
        counts[asset] = {cell: {"existing_verified": verified[cell], "probe_attempts": tried[cell],
                                "probe_passed": passed[cell]} for cell in CELLS}

    durations = [attempt["duration_s"] for attempt in attempts]
    return {
        "run": header,
        "counts_by_stage": Counter(attempt["stage"] for attempt in attempts),
        "geometric_success_count": sum(attempt["geometry_seen"] for attempt in attempts),
        "timing": {**runtime, "attempt_total_s": round(sum(durations), 3),
                   "attempt_mean_s": round(statistics.mean(durations), 3),
                   "attempt_min_s": min(durations), "attempt_max_s": max(durations)},
        "gpu": {"peak_observed_mib": peak_used, "capacity_mib": peak_total, "peak_time": peak_time,
                "first_observed_mib": samples[0][1], "sample_count": len(samples)},
        "coverage": counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    result = summarize(args.run_dir)
    (args.run_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
