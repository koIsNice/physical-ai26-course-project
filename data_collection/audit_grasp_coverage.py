"""Measure grasp-state coverage from the states that issued each recorded action."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from compare_v6_grasps import URDF, franka_kinematics
from summarize_grasp import run_lengths


COLUMNS = ["episode_index", "frame_index", "observation.state", "action", "object_position.blue_cup"]


def audit(dataset):
    frames = pq.read_table(dataset / "data", columns=COLUMNS).sort_by(
        [("episode_index", "ascending"), ("frame_index", "ascending")])
    episode, frame, joint, action, blue = (np.asarray(frames[key].to_pylist()) for key in COLUMNS)
    palm, _ = franka_kinematics(URDF)(joint[:, :7])
    # Compare joints and cup pose at the same instant, before the recorded action.
    episode_indices = np.split(np.arange(len(episode)), np.flatnonzero(np.diff(episode)) + 1)
    pre_action_blue = blue.copy()
    for indices in episode_indices:
        pre_action_blue[indices[1:]] = blue[indices[:-1]]
    delta = palm - pre_action_blue
    is_open = (joint[:, 7:9].sum(axis=1) >= .072) & (action[:, 7] > 0)
    episodes, bins = [], Counter()
    windows, mixed_gripper_windows, real_action_steps = Counter(), Counter(), Counter()
    for indices in episode_indices:
        closed = action[indices, 7] < 0
        closes = [(first, end) for first, end in run_lengths(closed) if end - first >= 12]
        if not closes:
            continue
        # Count sampled start positions exactly as ACT does, excluding padded labels beyond the episode.
        start = np.arange(len(indices))
        prefix = np.r_[0, np.cumsum(closed)]
        for size in (25, 50, 100):
            stop = np.minimum(start + size, len(indices))
            length = stop - start
            count_closed = prefix[stop] - prefix[start]
            windows[size] += len(start)
            mixed_gripper_windows[size] += int(((count_closed > 0) & (count_closed < length)).sum())
            real_action_steps[size] += int(length.sum())
        first = closes[0][0]
        close = indices[first]
        before = indices[:first]
        # Inspect low, open-gripper poses before the first sustained close.
        low_open = before[is_open[before] & (delta[before, 2] >= .070) & (delta[before, 2] <= .110)]
        xy_error = np.linalg.norm(delta[low_open, :2], axis=1)
        direction_frames = {}
        for name, axis, sign in (("+X", 0, 1), ("-X", 0, -1), ("+Y", 1, 1), ("-Y", 1, -1)):
            direction = sign * delta[low_open, axis]
            off_center = direction >= np.maximum(.025, np.abs(delta[low_open, 1 - axis]))
            direction_frames[name] = int(off_center.sum())
            if direction_frames[name] >= 6:
                bins[name] += 1
        episodes.append({"episode": int(episode[close]), "close_frame": int(frame[close]),
                         "palm_minus_blue_at_close_cm": (100 * delta[close]).round(3).tolist(),
                         "persistent_close_runs": len(closes), "low_open_frames": int(len(low_open)),
                         "max_low_open_xy_cm": round(100 * float(xy_error.max(initial=0)), 3),
                         "low_open_offset_frames": direction_frames})
    if len(episodes) != len(np.unique(episode)):
        raise ValueError("Some demonstrations have no sustained close; inspect their commands.")
    offsets = np.asarray([row["palm_minus_blue_at_close_cm"] for row in episodes])
    return {"dataset": dataset.name, "episodes": len(episodes),
            "close_xy_cm": dict(zip(("p50", "p90", "max"), np.quantile(np.linalg.norm(offsets[:, :2], axis=1), [.5, .9, 1]).round(3))),
            "close_z_cm": dict(zip(("min", "p50", "max"), np.quantile(offsets[:, 2], [0, .5, 1]).round(3))),
            "episodes_with_multiple_closes": sum(row["persistent_close_runs"] > 1 for row in episodes),
            "episodes_with_six_low_open_offset_frames": dict(bins),
            "gripper_window_composition": {size: {"windows": windows[size],
                                                    "mixed_open_close_windows": mixed_gripper_windows[size],
                                                    "mixed_fraction": round(mixed_gripper_windows[size] / windows[size], 5),
                                                    "pad_fraction": round(1 - real_action_steps[size] / (size * windows[size]), 5)}
                                            for size in windows},
            "rows": episodes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("datasets", nargs="+", type=Path)
    args = parser.parse_args()
    reports = [audit(dataset) for dataset in args.datasets]
    args.output.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    for report in reports:
        print(json.dumps({key: value for key, value in report.items() if key != "rows"}))
