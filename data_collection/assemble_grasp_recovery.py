"""Verify saved grasp-correction episodes and merge them with their baseline."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from assemble_v7 import assemble
from audit_grasp_coverage import COLUMNS, audit
from compare_v6_grasps import URDF, franka_kinematics
from cup_grasp_recovery import DIRECTIONS, grasp_status
from fill_eval_grid import CELLS, cells_for
from verify_v7_students import read_log


def verify(source, run):
    header, *attempts = read_log(run / "attempts.jsonl")
    target = header["target_successes"]
    accepted = [row for row in attempts if row["accepted"]]
    if not header["grasp_recovery"] or len(accepted) != target:
        raise ValueError("Collection did not finish with the requested grasp corrections.")
    frames = pq.read_table(source / "data", columns=COLUMNS).sort_by(
        [("episode_index", "ascending"), ("frame_index", "ascending")])
    episodes, _, joints, actions, blue = (np.asarray(frames[key].to_pylist()) for key in COLUMNS)
    palm, _ = franka_kinematics(URDF)(joints[:, :7])
    # The archive pairs pre-action joints with post-action cup poses. Use the
    # previous cup pose within the episode to recover what the teacher saw.
    samples = np.split(np.arange(len(episodes)), np.flatnonzero(np.diff(episodes)) + 1)
    pre_action_blue = blue.copy()
    for indices in samples:
        pre_action_blue[indices[1:]] = blue[indices[:-1]]
    delta = palm - pre_action_blue
    lights, directions, result = Counter(), Counter(), []
    for indices, row in zip(samples, accepted, strict=True):
        evidence = row["grasp_recovery"]
        name = evidence["direction"]
        direction = np.asarray(DIRECTIONS[name])
        cell = cells_for(row["first_frame_factors"])["rect_light"]
        if cell != tuple(row["profile"]["target_cells"]["rect_light"]):
            raise ValueError(f"Recorded lighting missed its target in attempt {row['attempt']}.")
        lights[cell] += 1
        directions[name] += 1
        offset, realigned = (evidence[event]["step"] - 6 for event in ("offset", "realigned"))
        if not 5 <= offset < realigned < len(indices):
            raise ValueError(f"Grasp correction is outside the saved episode in attempt {row['attempt']}.")
        window = indices[offset - 5:realigned + 1]
        if np.any(actions[indices[:realigned + 1], 7] <= 0) or np.any(joints[window, 7:9].sum(axis=1) < .072):
            raise ValueError(f"The gripper was not held open throughout correction {row['attempt']}.")
        for event, check in (("offset", indices[offset - 5:offset + 1]), ("realigned", indices[realigned:realigned + 1])):
            if any(grasp_status(delta[i], direction, actions[i, 7], joints[i, 7:9].sum()) != event for i in check):
                raise ValueError(f"Saved frames do not reproduce {event} for attempt {row['attempt']}.")
            np.testing.assert_allclose(delta[check[-1]], evidence[event]["palm_minus_blue_m"], atol=.001, rtol=0)
        result.append({"episode": int(episodes[indices[0]]), "attempt": row["attempt"], "direction": name,
                       "light_cell": list(cell), "offset_frame": offset, "realigned_frame": realigned,
                       "palm_minus_blue_xy_cm": (100 * delta[indices[[offset, realigned]], :2]).round(3).tolist()})
    if lights != {cell: target // 16 for cell in CELLS} or directions != {name: target // 4 for name in DIRECTIONS}:
        raise ValueError("Saved examples do not cover every scheduled direction and light cell.")
    report = {"attempts": len(attempts), "accepted": target, "direction_counts": directions,
              "light_cell_counts": {f"{x},{y}": count for (x, y), count in sorted(lights.items())}, "rows": result}
    (run / "grasp-recovery-verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def record_training_indices(dataset, base_count, witnesses):
    frames = pq.read_table(dataset / "data", columns=["index", "episode_index", "frame_index"]).sort_by("index")
    index, episode, frame = (np.asarray(frames[key].to_pylist()) for key in ("index", "episode_index", "frame_index"))
    if not np.array_equal(index, np.arange(len(index))):
        raise ValueError("Merged datasets must use contiguous sample indices.")
    excluded = np.zeros(len(index), dtype=bool)
    for witness in witnesses:
        new_episode = base_count + witness["episode"]
        selected = episode == new_episode
        if selected.sum() <= witness["realigned_frame"]:
            raise ValueError(f"Merged episode {new_episode} no longer aligns with its correction witness.")
        excluded |= selected & (frame < witness["offset_frame"])
    if excluded.sum() == 0 or (episode[excluded] < base_count).any():
        raise ValueError("Only deliberate detours in new episodes should be excluded.")
    meta = dataset / "meta"
    np.save(meta / "grasp-detour-mask.npy", excluded, allow_pickle=False)
    report = {"dataset": str(dataset), "frames": len(index), "base_episodes": base_count,
              "excluded_anchors": int(excluded.sum()), "training_anchors": int((~excluded).sum()),
              "witnesses": witnesses}
    (meta / "grasp-training-indices.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def join_collections(source, extra_source, run, extra_run, combined_source, combined_run):
    from lerobot.datasets.aggregate import aggregate_datasets

    first, *attempts = read_log(run / "attempts.jsonl")
    extra, *extras = read_log(extra_run / "attempts.jsonl")
    features = ("grasp_recovery", "grasp_recovery_waypoints", "grasp_recovery_diagonal_x", "eval_sha256", "reserved_starts")
    if any(first[key] != extra[key] for key in features):
        raise ValueError("The original and supplemental collection use different validation settings.")
    combined = [dict(first, supplemental_collection=str(extra_run))]
    for rows, directory in ((attempts, run), (extras, extra_run)):
        combined.extend(dict(row, attempt=index, source_attempt=row["attempt"], source_run=str(directory))
                        for index, row in enumerate(rows, start=len(combined)))
    if sum(row["accepted"] for row in combined[1:]) != first["target_successes"]:
        raise ValueError("The joined collections do not meet the original success quota.")
    combined_run.mkdir(exist_ok=True)
    (combined_run / "attempts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in combined), encoding="utf-8")
    if not combined_source.exists():
        aggregate_datasets([f"local/{path.name}" for path in (source, extra_source)], f"local/{combined_source.name}",
                           roots=[source, extra_source], aggr_root=combined_source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "source", "output", "run"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--supplement", type=Path, nargs=4, metavar=("DATASET", "RUN", "JOINED_DATASET", "JOINED_RUN"))
    args = parser.parse_args()
    base, source, output, run = (path.resolve() for path in (args.base, args.source, args.output, args.run))
    if args.supplement:
        supplement, supplement_run, joined_source, joined_run = (path.resolve() for path in args.supplement)
        join_collections(source, supplement, run, supplement_run, joined_source, joined_run)
        source, run = joined_source, joined_run
    verification = verify(source, run)
    assemble(base, source, output, run, expected_counts=(119, verification["accepted"]))
    record_training_indices(output, 119, verification["rows"])
    reports = [audit(dataset) for dataset in (base, source, output)]
    (run / "grasp-coverage.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
