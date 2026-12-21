"""Phase labels and frame selection for three ACT specialists."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from summarize_grasp import run_lengths


PHASES = ("grasp-lift", "carry-align", "place-retreat")
OVERLAP = 25
LIFT_M = .085
NEAR_PINK_M = .045


def spans(mask, minimum):
    return [(start, stop) for start, stop in run_lengths(mask) if stop - start >= minimum]


def phase_marks(blue, pink, state, commands):
    pair = blue - pink
    opened = (state[:, 7:] >= .035).all(axis=1)
    closed_before = np.r_[False, commands[:-1] < 0]
    gap = state[:, 7:9].sum(axis=1)
    geometry = ((np.abs(pair[:, :2]) <= .02).all(axis=1)
                & (pair[:, 2] >= .08) & (pair[:, 2] <= .10))
    steady_stack = spans(geometry & opened, 30)
    if not steady_stack:
        raise ValueError("No 30-frame released stack.")
    final_stack = steady_stack[-1][0]
    releases = np.flatnonzero(closed_before[:final_stack + 1] & (commands[:final_stack + 1] >= 0))
    if not releases.size:
        raise ValueError("No successful release command.")
    release = int(releases[-1])
    last_open = np.flatnonzero(commands[:release] >= 0)
    close = int(last_open[-1] + 1) if last_open.size else 0
    held = closed_before & (gap >= .027) & (gap <= .074)
    held[:close] = False
    held[release:] = False
    lifted = blue[:, 2] >= np.median(blue[12:24, 2]) + LIFT_M
    lift_runs = spans(held & lifted, 6)
    if not lift_runs:
        raise ValueError("No sustained held lift preceding final release.")
    carry = int(lift_runs[0][0] + 5)
    approach = held & (np.linalg.norm(pair[:, :2], axis=1) <= NEAR_PINK_M) & (pair[:, 2] >= .09)
    approach[:carry] = False
    arrivals = spans(approach, 6)
    if not arrivals:
        raise ValueError("No sustained holding position near pink.")
    settle = int(arrivals[0][0] + 5)
    return carry, settle, release, close


def label_dataset(dataset, output):
    columns = ["index", "episode_index", "frame_index", "observation.state", "action",
               "object_position.blue_cup", "object_position.pink_cup"]
    rows = pq.read_table(dataset / "data", columns=columns).sort_by("index").to_pydict()
    np.testing.assert_array_equal(rows["index"], np.arange(len(rows["index"])))
    ids = np.asarray(rows["episode_index"])
    frame = np.asarray(rows["frame_index"])
    state = np.asarray(rows["observation.state"])
    actions = np.asarray(rows["action"])
    blue = np.asarray(rows[columns[-2]])
    pink = np.asarray(rows[columns[-1]])
    intervals = []
    for episode in np.unique(ids):
        indexes = np.flatnonzero(ids == episode)
        start, stop = int(indexes[0]), int(indexes[-1] + 1)
        view = slice(start, stop)
        np.testing.assert_array_equal(frame[view], np.arange(stop - start))
        try:
            carry, align, release, close = phase_marks(blue[view], pink[view], state[view], actions[view, 7])
        except ValueError as error:
            raise ValueError(f"Cannot label episode {episode}: {error}") from error
        if not 0 <= close <= carry < align < release < stop - start:
            raise ValueError(f"Invalid phase order in episode {episode}.")
        intervals.append({"episode": int(episode), "start": start, "stop": stop,
                          "carry": start+carry, "align": start+align,
                          "release": start+release, "close": start+close})
    if len(intervals) != 335 or len(ids) != 252008:
        raise ValueError("Expected all 335 verified demonstrations.")
    boundaries = ("start", "carry", "align", "stop")
    phase_sizes = {name: sum(row[end] - row[begin] for row in intervals)
                   for name, begin, end in zip(PHASES, boundaries[:-1], boundaries[1:], strict=True)}
    output.write_text(json.dumps({"dataset": str(dataset.resolve()), "frames": len(ids),
                                 "episodes": intervals, "exclusive_frames": phase_sizes,
                                 "overlap_frames": OVERLAP}, indent=2) + "\n", encoding="utf-8")
    print("Labeled", len(intervals), "episodes:", phase_sizes, flush=True)


class PhaseDataset:
    def __init__(self, dataset, manifest, phase):
        spec = json.loads(Path(manifest).read_text(encoding="utf-8"))
        if len(dataset) != spec["frames"] or Path(dataset.root).resolve() != Path(spec["dataset"]):
            raise ValueError("Phase labels belong to a different dataset.")
        phase_index = PHASES.index(phase)
        self.dataset = dataset
        anchors, stops = [], []
        for row in spec["episodes"]:
            marks = [row[k] for k in ("start", "carry", "align", "stop")]
            first = max(marks[0], marks[phase_index] - OVERLAP)
            last = min(marks[-1], marks[phase_index+1] + OVERLAP)
            anchors.append(np.arange(first, last))
            stops.append(np.full(last-first, last))
        self.anchors = np.concatenate(anchors)
        self.stops = np.concatenate(stops)
        self.num_frames = len(self.anchors)

    def __getattr__(self, key):
        dataset = self.__dict__.get("dataset")
        if dataset is None:
            raise AttributeError(key)
        return getattr(dataset, key)

    def __len__(self):
        return self.num_frames

    def __getitem__(self, index):
        anchor = int(self.anchors[index])
        sample = self.dataset[anchor]
        valid = int(self.stops[index] - anchor)
        if valid < len(sample["action_is_pad"]):
            pad = sample["action_is_pad"].clone()
            pad[valid:] = True
            sample = {**sample, "action_is_pad": pad}
        return sample
