"""Audit persisted scene factors, strict end states, and both camera streams."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from collect_gap import OPEN_FINGER_M, STABLE_FRAMES, WRIST_CLEARANCE_M
from summarize_eval_probe import AXES, CELLS, bin_start


def verify(dataset_path, metrics_path):
    root = Path(__file__).resolve().parent
    os.environ["HF_HOME"] = str(root / "kit-local/cache/huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(root / "hf-ds")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    header, *attempts = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    accepted = [row for row in attempts if row["accepted"]]
    grid = header.get("grid_source") or header.get("joint_grid_replay")
    if header.get("joint_grid_replay"):
        from fill_joint_grid import JointGridFill

        joint_verifier = JointGridFill(header["joint_grid_replay"])
    if not header["record"] or (not grid and len(accepted) != header["target_successes"]):
        raise ValueError("The logged strict successes do not match the requested dataset size.")
    if grid:
        from fill_eval_grid import CELLS as GRID_CELLS, cells_for

        coverage_labels = tuple(f"{i},{j}" for i, j in GRID_CELLS)
    else:
        coverage_labels = CELLS
    info = json.loads((dataset_path / "meta/info.json").read_text(encoding="utf-8"))
    assert info["total_episodes"] == len(accepted)
    columns = ["episode_index", "frame_index", "observation.state", "object_position.blue_cup",
               "object_position.pink_cup", "lighting.rect_light"]
    table = pq.read_table(dataset_path / "data", columns=columns).to_pydict()
    ids = np.asarray(table["episode_index"])
    frame_index = np.asarray(table["frame_index"])
    fingers = np.asarray(table["observation.state"])[:, 7:]
    blue = np.asarray(table["object_position.blue_cup"])
    pink = np.asarray(table["object_position.pink_cup"])
    lights = np.asarray(table["lighting.rect_light"])
    assert np.array_equal(np.unique(ids), np.arange(len(accepted))) and len(ids) == info["total_frames"]

    repo = f"{dataset_path.parent.name}/{dataset_path.name}"
    dataset = LeRobotDataset(repo, root=dataset_path, video_backend="pyav")
    coverage = {asset: Counter(dict.fromkeys(coverage_labels, 0)) for asset in AXES}
    entries = []
    for episode, attempt in enumerate(accepted):
        indices = np.flatnonzero(ids == episode)
        indices = indices[np.argsort(frame_index[indices])]
        assert np.array_equal(frame_index[indices], np.arange(len(indices))), episode
        first, last = indices[0], indices[-1]
        assert attempt["completed"] and attempt["hand_above_blue_cm"] >= WRIST_CLEARANCE_M * 100
        assert attempt["final_stable_frames"] >= STABLE_FRAMES
        relative = blue[indices] - pink[indices]
        stacked = (np.abs(relative[:, :2]) <= 0.02).all(axis=1) & (relative[:, 2] >= 0.08) & (relative[:, 2] <= 0.10)
        released = stacked & (fingers[indices] >= OPEN_FINGER_M).all(axis=1)
        suffix = int(np.argmax(np.r_[~released[::-1], True]))
        assert suffix >= STABLE_FRAMES, (episode, suffix)

        start = {"object_position": {"blue_cup": blue[first].tolist(), "pink_cup": pink[first].tolist()},
                 "lighting": {"rect_light": lights[first].tolist()}}
        reset_drift = {}
        for cup in ("blue_cup", "pink_cup"):
            recorded_xy = np.asarray(start["object_position"][cup][:2])
            drift = recorded_xy - np.asarray(attempt["start"]["object_position"][cup][:2])
            assert np.linalg.norm(drift) <= 0.008, (episode, cup, drift)
            assert (np.abs(recorded_xy - AXES[cup][1]) <= 0.10).all(), (episode, cup, recorded_xy)
            reset_drift[cup] = (drift * 1000).round(3).tolist()
        assert np.allclose(start["lighting"]["rect_light"], attempt["start"]["lighting"]["rect_light"], atol=0.002, rtol=0)
        if grid:
            measured = cells_for(start)
            assert all(cell is not None for cell in measured.values()), (episode, measured)
            assert measured == cells_for(attempt["first_frame_factors"]), (episode, measured)
            if header.get("relative_grid"):
                from fill_relative_grid import relative_cell

                cell = relative_cell(start)
                assert cell is not None and cell == relative_cell(attempt["first_frame_factors"]), (episode, cell)
            if header.get("joint_grid_replay") and not joint_verifier.permits_save(attempt["profile"], start):
                raise ValueError(f"Saved episode {episode} did not match its joint-grid target.")
            cells = {asset: f"{cell[0]},{cell[1]}" for asset, cell in measured.items()}
            reset_cells = cells_for(attempt["start"])
        else:
            cells = {asset: bin_start(start, asset) for asset in AXES}
            reset_cells = {asset: bin_start(attempt["start"], asset) for asset in AXES}
            assert reset_cells == {"blue_cup": "LL", "pink_cup": "LL" if attempt["profile"] == "pink-low-low" else "LH",
                                   "rect_light": "LL"}, (episode, reset_cells)
        for asset, cell in cells.items():
            coverage[asset][cell] += 1

        metadata = dataset.meta.episodes[episode]
        offsets = int(metadata["dataset_from_index"]), int(metadata["dataset_to_index"]) - 1
        assert offsets[1] - offsets[0] + 1 == len(indices)
        task = None
        for index in offsets:
            sample = dataset[index]
            task = sample["task"]
            assert sample["observation.state"].shape == (9,) and sample["action"].shape == (8,)
            for camera in ("front", "wrist"):
                image = sample[f"observation.images.{camera}"]
                assert tuple(image.shape) == (3, 480, 640) and float(image.std()) > 0.005, (episode, camera)
        entries.append({"episode": episode, "attempt": attempt["attempt"], "profile": attempt["profile"],
                        "frames": len(indices), "stable_released_frames": suffix,
                        "final_offset_cm": (100 * (blue[last] - pink[last])).round(3).tolist(),
                        "start": start, "cells": cells, "reset_cells": reset_cells,
                        "reset_to_first_frame_xy_mm": reset_drift, "task": task})
        if header.get("relative_grid"):
            entries[-1]["relative_cell"] = relative_cell(start)
        print(f"Verified episode {episode + 1}/{len(accepted)}", flush=True)

    return {"dataset": repo, "attempts": len(attempts), "accepted": len(accepted), "frames": len(ids),
            "fps": info["fps"], "coverage": coverage, "episodes": entries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("attempts", type=Path)
    args = parser.parse_args()
    summary = verify(args.dataset.resolve(strict=True), args.attempts)
    output = args.attempts.parent / "dataset-verification.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(output)
