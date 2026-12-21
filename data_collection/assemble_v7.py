"""Verify the seated teacher's saved episodes and merge them with the v6 dataset."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from assemble_v6 import displacement_and_holdout
from collect_gap import WRIST_CLEARANCE_M
from compare_v6_grasps import URDF, franka_kinematics
from fill_eval_grid import CELLS, CUPS, cells_for, starts_from_dataset
from fill_relative_grid import coverage_report
from fill_v6_quotas import HELDOUT_MARGIN_M, benchmark_starts, cups_xy, max_cup_distance
from verify_eval_collection import verify


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def absolute_counts(starts):
    measured = [cells_for(row) for row in starts]
    output = {}
    for cup in CUPS:
        counts = Counter(row[cup] for row in measured)
        output[cup] = {f"{i},{j}": counts[i, j] for i, j in CELLS}
    return output


def assemble(base, new, destination, run, *, expected_counts=(79, 40)):
    audit = verify(new, run / "attempts.jsonl")
    if audit["accepted"] != expected_counts[1]:
        raise ValueError(f"Expected {expected_counts[1]} audited, strictly successful teacher episodes.")
    (run / "dataset-verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    meta = [read_json(path / "meta/info.json") for path in (base, new)]
    if tuple(entry["total_episodes"] for entry in meta) != expected_counts:
        raise ValueError("The source episode counts do not match the requested merge.")
    base_starts, new_starts = (starts_from_dataset(path) for path in (base, new))
    fixed = [cups_xy(start) for start in benchmark_starts().values()]
    header, *attempts = [json.loads(line) for line in (run / "attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    heldout = [tuple(map(tuple, xy)) for xy in header["reserved_starts"]]
    if any(min(max_cup_distance(cups_xy(row), test) for test in fixed) <= HELDOUT_MARGIN_M
           for row in base_starts + new_starts):
        raise ValueError("A training start is too close to one of the five fixed evaluation starts.")
    if any(min(max_cup_distance(cups_xy(row), test) for test in heldout) <= HELDOUT_MARGIN_M
           for row in new_starts):
        raise ValueError("New demonstrations overlap a reserved teacher evaluation start.")
    summary = {"before": coverage_report(base_starts), "added": coverage_report(new_starts),
               "merged": coverage_report(base_starts + new_starts)}
    if summary["added"]["relative_outside"] or summary["added"]["paired_outside"]:
        raise ValueError("The new batch contains a start outside the public evaluation bounds.")

    columns = ["episode_index", "frame_index", "observation.state", "object_position.blue_cup"]
    teacher = pq.read_table(new / "data", columns=columns).sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    indices = np.asarray(teacher["episode_index"])
    ends = np.flatnonzero(np.r_[np.diff(indices) != 0, True])
    joints = np.asarray(teacher["observation.state"].to_pylist())[:, :7]
    poses = franka_kinematics(URDF)
    palm, _ = poses(joints[ends])
    previous_palm, _ = poses(joints[ends - 1])
    last_cup_z = np.asarray(teacher["object_position.blue_cup"].to_pylist())[ends, 2]
    # The course frame stores pre-action joints and post-action object positions.
    # Estimate the post-action hand height using the preceding joint displacement.
    pre_action_clearance = palm[:, 2] - last_cup_z
    estimated_clearance = pre_action_clearance + palm[:, 2] - previous_palm[:, 2]
    accepted_attempts = [row for row in attempts if row["accepted"]]
    if [entry["frames"] for entry in audit["episodes"]] != [row["steps"] - 5 for row in accepted_attempts]:
        raise ValueError("Stored terminal frame does not align with the live acceptance step.")
    live_clearance = np.asarray([row["hand_above_blue_cm"] / 100 for row in accepted_attempts])
    maximum_error = float(np.max(np.abs(estimated_clearance - live_clearance)))
    if float(live_clearance.min()) < WRIST_CLEARANCE_M or maximum_error > 0.001:
        raise ValueError("The terminal wrist clearance fails live acceptance or the time-aligned FK check.")

    if not destination.exists():
        aggregate_datasets([f"local/{base.name}", f"local/{new.name}"], f"local/{destination.name}",
                           roots=[base, new], aggr_root=destination)
    dataset = LeRobotDataset(f"local/{destination.name}", root=destination, video_backend="pyav")
    if dataset.num_episodes != sum(expected_counts) or dataset.num_frames != sum(d["total_frames"] for d in meta):
        raise ValueError("Merged data shape does not match both audited sources.")
    if coverage_report(starts_from_dataset(destination)) != summary["merged"]:
        raise ValueError("Merged coverage differs from source first frames.")
    for index in (0, meta[0]["total_frames"] - 1, meta[0]["total_frames"], dataset.num_frames - 1):
        for name in ("front", "wrist"):
            image = dataset[index][f"observation.images.{name}"]
            assert tuple(image.shape) == (3, 480, 640) and float(image.std()) > .005
    report = {"dataset": f"local/{destination.name}", "episodes": dataset.num_episodes, "frames": dataset.num_frames,
              "fps": dataset.fps, "attempts": audit["attempts"], "teacher_episodes": audit["accepted"],
              "teacher_frames": audit["frames"], "holdouts": len(heldout),
              "unsaved_final_phases": dict(Counter(row["last_phase"] for row in attempts if not row["accepted"])),
              "teacher_nearest_reserved_cm": round(100 * min(
                  max_cup_distance(cups_xy(row), test) for row in new_starts for test in heldout), 3),
              "minimum_teacher_wrist_clearance_cm": round(100 * float(live_clearance.min()), 4),
              "minimum_teacher_pre_action_wrist_clearance_cm": round(100 * float(pre_action_clearance.min()), 4),
              "maximum_teacher_wrist_estimate_error_mm": round(1000 * maximum_error, 4),
              "absolute_xy_cells": {label: absolute_counts(group)
                                    for label, group in (("before", base_starts), ("added", new_starts),
                                                         ("merged", base_starts + new_starts))},
              "displacement": {label: displacement_and_holdout(group, fixed)
                               for label, group in (("before", base_starts), ("added", new_starts),
                                                    ("merged", base_starts + new_starts))}, **summary}
    (run / "coverage-comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{destination.name} | {dataset.num_episodes} episodes | {dataset.num_frames} frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "teacher", "output", "run"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    assemble(args.base.resolve(), args.teacher.resolve(), args.output.resolve(), args.run.resolve())
