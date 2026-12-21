"""Read the recorded slip and regrasp events back from the saved teacher episodes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from cup_grasp_recovery import EmptyGraspRecoveryWitness, SlipRecoveryWitness
from verify_eval_collection import verify
from verify_v7_students import read_log


def audit(dataset, attempts):
    header, *rows = read_log(attempts)
    if not header.get("slip_recovery") or len(rows) != header["pinned_attempts"]:
        raise ValueError("The pinned slip-recovery schedule is incomplete.")
    empty_grasp = header.get("empty_grasp_recovery", False)
    failure_kind, reopened = (("empty_grasp", "opened_after_empty_grasp") if empty_grasp
                              else ("slip", "opened_after_slip"))
    quality = verify(dataset, attempts)
    accepted = [row for row in rows if row["accepted"]]
    columns = ["episode_index", "frame_index", "observation.state", "action", "object_position.blue_cup"]
    frames = pq.read_table(dataset / "data", columns=columns).sort_by([
        ("episode_index", "ascending"), ("frame_index", "ascending"),
    ])
    episode, frame, state, action, blue = (np.asarray(frames[key].to_pylist()) for key in columns)
    verified = []
    for number, row in enumerate(accepted):
        indices = np.flatnonzero(episode == number)
        first_recorded_step = row["steps"] - len(indices) + 1
        if first_recorded_step != 6 or not np.array_equal(frame[indices], np.arange(len(indices))):
            raise ValueError("Recorded frame indices do not align with the live episode.")
        witness = EmptyGraspRecoveryWitness() if empty_grasp else SlipRecoveryWitness()
        for before_action, after_action in zip(indices[:-1], indices[1:], strict=True):
            step = int(frame[before_action]) + first_recorded_step
            gap = float(state[after_action, 7:9].sum())
            witness.observe(step, blue[before_action], float(action[before_action, 7]), gap)
        for event in (failure_kind, reopened, "lift_after_regrasp"):
            if not witness.complete or abs(witness.events[event]["step"] - row["slip_recovery"][event]["step"]) > 1:
                raise ValueError(f"Stored physical evidence does not verify {event} in episode {number}.")
        # Prefer the later observation if recording moves a threshold crossing by one frame.
        first_safe = max(witness.events[failure_kind]["first_training_step"],
                         row["slip_recovery"][failure_kind]["first_training_step"])
        verified.append({"episode": number, "attempt": row["attempt"], "events": witness.events,
                         "first_recovery_frame": first_safe - first_recorded_step})
    return {"quality": quality, "accepted_regrasps": verified, "failure_kind": failure_kind}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("attempts", type=Path)
    args = parser.parse_args()
    result = audit(args.dataset.resolve(strict=True), args.attempts)
    output = args.attempts.parent / ("empty-grasp-recovery-verification.json"
                                     if result["failure_kind"] == "empty_grasp" else "slip-recovery-verification.json")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output)
