"""Summarize scripted demonstrations and the actuator/pose traces from audit_grasp.py."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from audit_grasp import DATASET


def run_lengths(mask):
    bounds = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0))
    return list(zip(bounds[::2], bounds[1::2], strict=True))


def summarize_trial(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    states = {key: np.array([row[key] for row in rows]) for key in ("hand", "blue", "pink", "fingers")}
    command = np.array([row["action"][7] for row in rows[:-1]])
    finger_targets = np.array([row["finger_targets"] for row in rows[:-1]])
    close = command < 0
    assert np.allclose(finger_targets, np.where(close[:, None], 0.0, 0.04))

    hand_delta = (states["hand"][:-1] - states["blue"][:-1]) * 100
    # The script grasps with the palm body approximately 8 cm above the cup root.
    hand_grasp_error = np.linalg.norm(hand_delta - np.array([0, 0, 8]), axis=1)
    closest_closed = int(np.where(close, hand_grasp_error, np.inf).argmin()) if close.any() else None
    close_runs = run_lengths(close)
    first_held_close = next((int(start) for start, stop in close_runs if stop - start >= 12), None)
    finger_gap = states["fingers"].sum(axis=1) * 1000
    hand_distances = np.linalg.norm(np.diff(states["hand"][:241], axis=0), axis=1)
    lift = (states["blue"][:, 2] - states["blue"][0, 2]) * 100
    first_lift = next((int(start) for start, stop in run_lengths(lift >= 3) if stop - start >= 12), None)
    relative = (states["blue"] - states["pink"]) * 100
    course_success = (np.abs(relative[:, :2]) <= 2).all(axis=1) & (relative[:, 2] >= 8) & (relative[:, 2] <= 10)
    open_gripper = (states["fingers"] >= 0.035).all(axis=1)
    stable_released = any(stop - start >= 30 for start, stop in run_lengths(course_success & open_gripper))
    return {
        "steps": int(command.size),
        "close_pct": round(float(close.mean()) * 100, 1),
        "close_switches": int(np.count_nonzero(close[1:] != close[:-1])),
        "longest_closed_frames": int(max((stop - start for start, stop in close_runs), default=0)),
        "first_close_at_least_12_frames_s": None if first_held_close is None else round(first_held_close / 60, 2),
        "hand_travel_first_4s_m": round(float(hand_distances.sum()), 3),
        "hand_speed_p95_first_4s_m_s": round(float(np.quantile(hand_distances * 60, 0.95)), 3),
        "min_grasp_error_on_close_cm": None if closest_closed is None else round(float(hand_grasp_error[closest_closed]), 2),
        "closest_closed_hand_minus_blue_xyz_cm": None if closest_closed is None else hand_delta[closest_closed].round(2).tolist(),
        "min_finger_gap_mm": round(float(finger_gap.min()), 2),
        "max_blue_lift_cm": round(float(lift.max()), 2),
        "first_sustained_lift_s": None if first_lift is None else round(first_lift / 60, 2),
        "course_success": bool(course_success.any()),
        "stable_released": stable_released,
    }


def summarize_demos():
    fields = ["episode_index", "action", "observation.state", "object_position.blue_cup",
              "object_position.pink_cup", "lighting.rect_light"]
    data = pq.read_table(DATASET / "data", columns=fields).to_pydict()
    episodes = np.asarray(data["episode_index"])
    results = []
    for i in np.unique(episodes):
        mask = episodes == i
        action = np.asarray(data["action"])[mask, 7]
        assert set(action) == {-1.0, 1.0}
        [(start, stop)] = run_lengths(action < 0)
        blue = np.asarray(data["object_position.blue_cup"])[mask]
        pink = np.asarray(data["object_position.pink_cup"])[mask]
        light = np.asarray(data["lighting.rect_light"])[mask]
        fingers = np.asarray(data["observation.state"])[mask, 7:]
        lift = (blue[:, 2] - blue[0, 2]) * 100
        results.append({
            "episode": int(i + 1),
            "first_close_frame": int(start),
            "closed_frames": int(stop - start),
            "first_sustained_lift_frame": int(next(a for a, b in run_lengths(lift >= 3) if b-a >= 12)),
            "finger_gap_20_frames_after_close_mm": round(float(fingers[start + 20].sum()) * 1000, 1),
            "max_blue_lift_cm": round(float(lift.max()), 2),
            "start_blue_xy": blue[0, :2].tolist(), "start_pink_xy": pink[0, :2].tolist(),
            "start_light": light[0].tolist(),
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    args = parser.parse_args()
    traces = sorted(args.trace_dir.glob("*.jsonl"))
    if not traces:
        raise ValueError(f"No trial traces found in {args.trace_dir}")
    results = {"demos": summarize_demos(), "trials": {p.stem: summarize_trial(p) for p in traces}}
    output = args.trace_dir.parent / "summary.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(output)
