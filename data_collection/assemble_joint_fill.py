"""Publish a local dataset only after the verified joint-grid quotas are complete."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

from collect_gap import OPEN_FINGER_M, STABLE_FRAMES, WRIST_CLEARANCE_M
from fill_eval_grid import starts_from_dataset
from fill_joint_grid import cup_distance, joint_cell, prepare
from fill_relative_grid import coverage_report
from joint_fill_progress import BASE, PLAN, ROOT, read, report


def merge_sources(sources, destination, *, link_videos):
    from lerobot.datasets import aggregate

    repo_ids = [f"local/{source.name}" for source in sources]
    repo_id = f"local/{destination.name}"
    if not link_videos:
        aggregate.aggregate_datasets(repo_ids, repo_id, roots=sources, aggr_root=destination)
        return

    def reject_concat(*_args, **_kwargs):
        raise RuntimeError("A linked video must occupy a separate, unmodified destination file.")

    def link_or_copy(source, target):
        try:
            os.link(source, target)
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 17):
                raise
            shutil.copy2(source, target)

    # One file per source video preserves its original timing and avoids a second physical copy.
    with (patch.object(aggregate, "shutil", SimpleNamespace(copy=link_or_copy)),
          patch.object(aggregate, "concatenate_video_files", reject_concat)):
        aggregate.aggregate_datasets(repo_ids, repo_id, roots=sources, aggr_root=destination,
                                     video_files_size_in_mb=1 / 2**20)


def assemble(destination, output):
    progress = report()
    if progress["covered_of_256"] != 256 or progress["remaining_quotas"]:
        raise ValueError("The verified source shards have not met all joint-grid quotas.")
    if destination.exists():
        audit = build_and_verify(destination, destination, progress)
    else:
        with TemporaryDirectory(prefix="joint-fill-stage-", dir=destination.parent) as scratch:
            staged = Path(scratch) / destination.name
            audit = build_and_verify(staged, destination, progress)
            staged.rename(destination)
    draft = output.with_suffix(".tmp")
    draft.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    draft.replace(output)


def check_merged_release(table, episodes):
    """Validate the stable open-gripper tail from the final on-disk rows."""
    fingers = np.asarray(table["observation.state"].to_pylist())[:, 7:]
    blue = np.asarray(table["object_position.blue_cup"].to_pylist())
    pink = np.asarray(table["object_position.pink_cup"].to_pylist())
    displacement = blue - pink
    stable = (
        (np.abs(displacement[:, :2]) <= .02).all(axis=1)
        & (displacement[:, 2] >= .08)
        & (displacement[:, 2] <= .10)
        & (fingers >= OPEN_FINGER_M).all(axis=1)
    )
    for episode in episodes:
        start, end = episode["dataset_from_index"], episode["dataset_to_index"]
        if end - start < STABLE_FRAMES or not stable[end - STABLE_FRAMES:end].all():
            raise ValueError(f"Stable open-gripper tail missing at local episode {episode['episode_index']}.")


def check_added_starts(starts, base_episodes):
    work = prepare(PLAN, ROOT, 1, 135)
    quotas = {joint_cell(profile): profile["quota"] for profile in work["profiles"]}
    baseline = Counter(map(joint_cell, starts[:base_episodes]))
    added = Counter(map(joint_cell, starts[base_episodes:]))
    if any(baseline[cell] or added[cell] < quota for cell, quota in quotas.items()):
        raise ValueError("Merged starts do not meet the prescribed quotas of the original empty cells.")
    if added.keys() - quotas.keys():
        raise ValueError("Merged additions include a start outside the prescribed target cells.")
    minimum = min(cup_distance(start, held)
                  for start in starts[base_episodes:] for held in work["reserved"])
    if minimum <= .012:
        raise ValueError("A merged training start is inside a held-out start's exclusion radius.")
    return {
        "verified_target_quotas": len(quotas),
        "held_out_starts": len(work["reserved"]),
        "closest_added_to_holdout_cm": minimum * 100,
    }


def check_collection_evidence(batches):
    clearances = []
    tails = []
    for batch in batches:
        attempts = Path(batch["attempts"])
        audit = read(attempts.with_name("dataset-verification.json"))
        lines = attempts.read_text(encoding="utf-8-sig").splitlines()
        rows = {row["attempt"]: row for row in map(json.loads, lines[1:]) if row["accepted"]}
        if audit["fps"] != 60 or len(rows) != len(audit["episodes"]):
            raise ValueError(f"Collection evidence differs from verified recording for {attempts}.")
        for episode in audit["episodes"]:
            attempt = rows[episode["attempt"]]
            clearance = attempt["hand_above_blue_cm"]
            tail = episode["stable_released_frames"]
            if not attempt["completed"] or clearance < WRIST_CLEARANCE_M * 100 or tail < STABLE_FRAMES:
                raise ValueError(f"Incomplete stack in verified evidence for {attempts}.")
            clearances.append(clearance)
            tails.append(tail)
    return {
        "verified_collection_episodes": len(clearances),
        "minimum_final_wrist_clearance_cm": min(clearances),
        "minimum_stable_released_frames": min(tails),
    }


def check_act_training_batch(destination, next_source_start, fps):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from torch.utils.data import default_collate

    chunk_size = 100
    dataset = LeRobotDataset(f"local/{destination.name}", root=destination, video_backend="pyav",
                             delta_timestamps={"action": [step / fps for step in range(chunk_size)]})
    samples = [dataset[next_source_start - 1], dataset[next_source_start]]
    fields = ("action", "action_is_pad", "observation.state",
              "observation.images.front", "observation.images.wrist")
    batch = default_collate([{key: sample[key] for key in fields} for sample in samples])
    if (batch["action"].shape != (2, chunk_size, 8)
            or batch["observation.state"].shape != (2, 9)
            or any(batch[camera].shape != (2, 3, 480, 640) for camera in fields[-2:])):
        raise ValueError("A merged two-source batch does not match the ACT input and target shapes.")
    expected_pad = torch.arange(chunk_size) > 0
    if not torch.equal(batch["action_is_pad"][0], expected_pad) or batch["action_is_pad"][1].any():
        raise ValueError("ACT targets cross an episode boundary or omit recorded actions.")
    if not torch.equal(batch["action"][0], batch["action"][0, 0].expand_as(batch["action"][0])):
        raise ValueError("Padding uses actions from outside the episode.")
    return {"samples": len(samples), "action_chunk_size": chunk_size}


def build_and_verify(destination, published_path, progress):
    sources = [BASE, *(Path(batch["dataset"]) for batch in progress["verified_shards"])]
    infos = [read(source / "meta/info.json") for source in sources]
    base_length = infos[0]["total_frames"]
    live_evidence = check_collection_evidence(progress["verified_shards"])
    if not destination.exists():
        videos, other = 0, 0
        for source in sources:
            for path in source.rglob("*"):
                if path.is_file():
                    if path.relative_to(source).parts[0] == "videos":
                        videos += path.stat().st_size
                    else:
                        other += path.stat().st_size
        free = shutil.disk_usage(destination.parent).free
        margin = 512 * 2**20
        if free < other + margin:
            raise OSError("Insufficient workspace space for the merged dataset metadata and validation.")
        merge_sources(sources, destination, link_videos=free < videos + other + margin)
    info = read(destination / "meta/info.json")
    if any(info[key] != sum(source[key] for source in infos) for key in ("total_episodes", "total_frames")):
        raise ValueError("Merged episode/frame totals differ from the verified shards.")
    actual_starts = starts_from_dataset(destination)
    if actual_starts != [start for source in sources for start in starts_from_dataset(source)]:
        raise ValueError("Merged start factors differ from the verified source order.")
    cell_counts = Counter(map(joint_cell, actual_starts))
    if len(cell_counts) != 256 or any(relative is None or light is None for relative, light in cell_counts):
        raise ValueError("The merged dataset does not cover all 256 joint cells.")
    verified_starts = check_added_starts(actual_starts, infos[0]["total_episodes"])
    original_rows = pq.read_table(BASE / "data").sort_by("index")
    merged_rows = pq.read_table(destination / "data", filters=[("index", "<", base_length)]).sort_by("index")
    if not original_rows.equals(merged_rows):
        raise ValueError("The v18 prefix changed while merging the new episodes.")

    from assemble_grasp_recovery import record_training_indices
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import torch

    manifest = read(BASE / "meta/grasp-training-indices.json")
    record_training_indices(destination, manifest["base_episodes"], manifest["witnesses"])
    indices_path = destination / "meta/grasp-training-indices.json"
    indices = read(indices_path)
    indices["dataset"] = str(published_path)
    indices_path.write_text(json.dumps(indices, indent=2) + "\n", encoding="utf-8")
    original_mask = np.load(BASE / "meta/grasp-detour-mask.npy", allow_pickle=False)
    merged_mask = np.load(destination / "meta/grasp-detour-mask.npy", allow_pickle=False)
    if not np.array_equal(original_mask, merged_mask[:base_length]) or merged_mask[base_length:].any():
        raise ValueError("The original training exclusions changed while extending v18.")
    merged = LeRobotDataset(f"local/{destination.name}", root=destination, video_backend="pyav")
    features = ("observation.images.front", "observation.images.wrist", "observation.state", "action")
    offset = 0
    episode_offset = 0
    provenance = []
    verified_added_video_frames = 0
    for source, source_info in zip(sources, infos, strict=True):
        dataset = LeRobotDataset(f"local/{source.name}", root=source, video_backend="pyav")
        frame_count = source_info["total_frames"]
        if source == BASE:
            video_checks = (0, frame_count - 1)
        else:
            columns = [key for key in original_rows.column_names if key not in ("index", "episode_index", "task_index")]
            original = pq.read_table(source / "data", columns=["index", *columns]).sort_by("index").select(columns)
            combined = pq.read_table(destination / "data", columns=["index", *columns],
                                     filters=[("index", ">=", offset), ("index", "<", offset + frame_count)])
            combined = combined.sort_by("index").select(columns).cast(original.schema)
            if not original.equals(combined):
                raise ValueError(f"Recorded state/action rows changed while merging {source.name}.")
            check_merged_release(combined, dataset.meta.episodes)
            video_checks = sorted({
                index for episode in dataset.meta.episodes
                for index in (episode["dataset_from_index"], episode["dataset_to_index"] - 1)
            })
            verified_added_video_frames += len(video_checks)
        for index in video_checks:
            before, after = dataset[index], merged[offset + index]
            if before["task"] != after["task"] or any(not torch.equal(before[key], after[key]) for key in features):
                raise ValueError(f"Merged camera/action sample differs from {source.name} at {index}.")
        provenance.append({
            "dataset": str(source),
            "episode_start": episode_offset,
            "episode_end_exclusive": episode_offset + source_info["total_episodes"],
            "frame_start": offset,
            "frame_end_exclusive": offset + source_info["total_frames"],
        })
        episode_offset += source_info["total_episodes"]
        offset += source_info["total_frames"]
    training_batch = check_act_training_batch(destination, base_length, info["fps"])
    return {
        **progress, **verified_starts, **live_evidence, "dataset": str(published_path),
        "verified_act_training_batch": training_batch,
        "coverage_before": coverage_report(actual_starts[:infos[0]["total_episodes"]]),
        "coverage_after": coverage_report(actual_starts),
        "episodes": merged.num_episodes, "frames": merged.num_frames,
        "verified_v18_prefix_frames": base_length, "verified_source_boundaries": len(sources),
        "verified_added_video_endpoint_frames": verified_added_video_frames,
        "verified_merged_release_tails": merged.num_episodes - infos[0]["total_episodes"],
        "shared_video_files": sum(path.stat().st_nlink > 1 for path in (destination / "videos").rglob("*.mp4")),
        "sources": provenance,
        "joint_cell_counts": [{"relative": relative, "lighting": light, "episodes": count}
                             for (relative, light), count in sorted(cell_counts.items())],
    }


if __name__ == "__main__":
    os.environ["HF_HOME"] = str(ROOT / "kit-local/cache/huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(ROOT / "hf-ds")
    os.environ["HF_HUB_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assemble(args.destination.resolve(), args.output)
