"""Align v6 ACT replays and verified demonstrations on sustained close commands."""

import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from summarize_grasp import run_lengths


SCENARIOS = ("original-3", "blue-low-x-high-y")
CUPS = ("blue_cup", "pink_cup")
BASELINE = Path("outputs/v6-collection/benchmark/act-h25/rollouts.jsonl")
DATASET = Path("datasets/local/cup-stacking-v6-79-verified")
URDF = Path("../dependencies/IsaacLab/source/isaaclab/isaaclab/controllers/config/data/lula_franka_gen.urdf")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def franka_chain(path):
    """Read the URDF chain from the robot base to the palm."""
    joints = {j.find("child").get("link"): j for j in ET.parse(path).getroot().findall("joint")}
    chain = []
    link = "panda_hand"
    while link != "panda_link0":
        joint = joints[link]
        origin = joint.find("origin")
        xyz = np.fromstring(origin.get("xyz"), sep=" ")
        fixed = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ") if joint.get("type") != "fixed" else None
        chain.append((xyz, fixed, axis))
        link = joint.find("parent").get("link")
    chain.reverse()
    return chain


def franka_kinematics(path, *, with_jacobian=False):
    """Follow the URDF chain to the palm and add the course TCP offset."""
    chain = franka_chain(path)

    def poses(q):
        base = Rotation.from_quat([0, 0, 0.707, 0.707]).as_matrix()
        position = np.tile([9.0, 6.0, 0.9], (len(q), 1))
        rotation = np.tile(base, (len(q), 1, 1))
        columns = iter(q.T)
        joint_axes, joint_origins = [], []
        for xyz, fixed, axis in chain:
            position += rotation @ xyz
            rotation = rotation @ fixed
            if axis is not None:
                if with_jacobian:
                    joint_origins.append(position.copy())
                    joint_axes.append(rotation @ axis)
                rotation = rotation @ Rotation.from_rotvec(next(columns)[:, None] * axis).as_matrix()
        tcp = position + 0.1034 * rotation[:, :, 2]
        if not with_jacobian:
            return position, tcp
        angular = np.stack(joint_axes, axis=1)
        linear = np.cross(angular, position[:, None, :] - np.stack(joint_origins, axis=1))
        return position, tcp, rotation, np.concatenate((linear, angular), axis=2).transpose(0, 2, 1)

    return poses


def trial_series(steps, blue, hand, tcp, finger, command, target_hand):
    return {"steps": steps, "blue": blue, "hand": hand, "tcp": tcp,
            "fingers": finger, "command": command, "target_hand": target_hand}


def replay_series(rows, poses):
    data = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    hand, tcp = poses(data["arm_position"])
    palm_error = np.linalg.norm(hand - data["hand"], axis=1) * 1000
    tcp_error = np.linalg.norm(tcp - data["tcp"], axis=1) * 1000
    validation = {"palm_error_p95_mm": float(np.quantile(palm_error, .95)),
                  "tcp_error_p95_mm": float(np.quantile(tcp_error, .95))}
    if max(validation.values()) > 1:
        raise ValueError(f"URDF cannot reconstruct archived poses within 1 mm: {validation}")
    target, _ = poses(data["arm_target"])
    # The replay records state after each action. Pair action t with state t-1.
    return trial_series(data["step"][1:], data["blue"][:-1], data["hand"][:-1], data["tcp"][:-1],
                        data["fingers"][:-1], data["gripper_command"][1:], target[1:]), validation


def demo_series(rows, poses):
    states = np.array([r["observation.state"] for r in rows])
    actions = np.array([r["action"] for r in rows])
    hand, tcp = poses(states[:, :7])
    target, _ = poses(actions[:, :7])
    return trial_series(np.array([r["frame_index"] for r in rows]),
                        np.array([r["object_position.blue_cup"] for r in rows]),
                        hand, tcp, states[:, 7:9], actions[:, 7], target)


def align(trial, ident, writer):
    steps, blue, hand, tcp, fingers, command, target = trial.values()
    hand_delta = 100 * (hand - blue)
    tcp_delta = 100 * (tcp - blue)
    xy = np.linalg.norm(tcp_delta[:, :2], axis=1)
    gap = 1000 * fingers.sum(axis=1)
    blue_lift = 100 * (blue[:, 2] - .9666)
    sustained = [(i, j) for i, j in run_lengths(command < 0) if j - i >= 12]
    events = []
    for event, (i, j) in enumerate(sustained, 1):
        horizon = slice(i, min(i + 61, len(steps)))
        closed = slice(i, j)
        nearest = i + xy[closed].argmin()
        hand_rise = (hand[:, 2] - hand[i, 2]) * 100
        target_rise = (target[:, 2] - target[i, 2]) * 100
        first_hand_rise = np.flatnonzero(hand_rise[closed] >= 3)
        snapshots = {}
        for offset in (0, 10, 20, 30, 60):
            k = i + offset
            if k < len(steps):
                snapshots[str(offset)] = [xy[k], hand_delta[k, 2], gap[k], hand_rise[k], blue_lift[k], target_rise[k]]
        events.append({
            "close_step": int(steps[i]), "closed_steps": int(j - i),
            "tcp_delta_at_close_cm": tcp_delta[i].tolist(), "tcp_xy_at_close_cm": xy[i],
            "hand_z_above_blue_at_close_cm": hand_delta[i, 2],
            "min_xy_while_closed_cm": xy[nearest], "hand_z_at_min_xy_cm": hand_delta[nearest, 2],
            "step_at_min_xy": int(steps[nearest]), "gap_at_min_xy_mm": gap[nearest],
            "min_gap_while_closed_mm": gap[closed].min(),
            "max_palm_rise_first_60_cm": hand_rise[horizon].max(),
            "max_target_palm_rise_first_60_cm": target_rise[horizon].max(),
            "max_palm_rise_while_closed_cm": hand_rise[closed].max(),
            "first_3_cm_palm_rise_offset_steps": int(first_hand_rise[0]) if first_hand_rise.size else None,
            "max_blue_lift_first_60_cm": blue_lift[horizon].max(),
            "max_blue_lift_while_closed_cm": blue_lift[closed].max(), "snapshots": snapshots,
        })
        for k in range(max(0, i - 30), min(i + 61, len(steps))):
            writer.writerow([*ident, event, k - i, steps[k], command[k], *tcp_delta[k], xy[k], hand_delta[k, 2],
                             *fingers[k]*1000, gap[k], hand_rise[k], target_rise[k], blue_lift[k]])
    return {"events": events, "max_blue_lift_cm": blue_lift[11:].max(),
            "sustained_lift": any(b-a >= 12 for a, b in run_lengths(blue_lift[11:] >= 3))}


def compare(output):
    poses = franka_kinematics(URDF)
    header, *baseline = read_jsonl(BASELINE)
    columns = ["episode_index", "frame_index", "observation.state", "action", "lighting.rect_light",
               *(f"object_position.{cup}" for cup in CUPS)]
    dataset = pq.read_table(DATASET / "data", columns=columns)
    starts = dataset.filter(np.asarray(dataset["frame_index"]) == 0).to_pylist()
    result = {}
    with (output / "aligned-close-windows.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario", "source", "take_or_episode", "close_event", "steps_from_close", "step",
                         "gripper_command", "tcp_minus_blue_x_cm", "tcp_minus_blue_y_cm", "tcp_minus_blue_z_cm",
                         "tcp_xy_cm", "palm_minus_blue_z_cm", "finger_1_mm", "finger_2_mm", "finger_gap_mm",
                         "palm_rise_cm", "target_palm_rise_cm", "blue_lift_cm"])
        for scenario in SCENARIOS:
            ref = next(r for r in baseline if r["scenario"] == scenario)
            entry = result[scenario] = {"original_rollout": ref, "replays": [], "demos": []}
            take_paths = sorted((output / scenario).glob("take-*"))
            if len(take_paths) != 3:
                raise ValueError(f"Expected three replays for {scenario}")
            for path in take_paths:
                settings, rollout = read_jsonl(path / "rollouts.jsonl")
                for key in ("scenario", "factors", "instruction", "checkpoint", "n_action_steps", "training_steps"):
                    assert rollout[key] == ref[key], (path, key)
                for key in ("seed", "eval_sha256", "fps", "max_steps"):
                    assert settings[key] == header[key], (path, key)
                rows = json.loads((path / "trajectory.json").read_text(encoding="utf-8"))
                assert [row["step"] for row in rows] == list(range(1, rollout["steps"] + 1))
                series, validation = replay_series(rows, poses)
                measured = align(series, (scenario, "replay", path.name), writer)
                assert measured["sustained_lift"] == rollout["lifted"], path
                close_distances = {onset["step"]: onset["tcp_xy_cm"] for onset in rollout["close_onsets"]}
                for event in measured["events"]:
                    assert abs(event["tcp_xy_at_close_cm"] - close_distances[event["close_step"]]) < .001, path
                entry["replays"].append({"take": path.name, "validation": validation,
                                         "rollout": rollout, **measured})

            def distance(row):
                offsets = [np.linalg.norm(np.array(row[f"object_position.{cup}"][:2]) -
                                          ref["factors"]["object_position"][cup][:2]) for cup in CUPS]
                return 100 * max(offsets)

            for start in sorted(starts, key=distance)[:2]:
                episode = start["episode_index"]
                rows = dataset.filter(np.asarray(dataset["episode_index"]) == episode).to_pylist()
                measured = align(demo_series(rows, poses), (scenario, "v6_demo", episode), writer)
                assert measured["sustained_lift"]
                entry["demos"].append({"dataset_episode_index": episode, "max_start_xy_gap_cm": distance(start),
                                       "start": {key: start[key] for key in columns if key.startswith(("object_", "lighting."))},
                                       **measured})
    path = output / "comparison.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    compare(parser.parse_args().output)
