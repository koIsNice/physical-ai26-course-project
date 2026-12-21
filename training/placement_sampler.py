"""Weight placement windows in the existing LeRobot dataset instead of changing examples."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch


PLACEMENT_WEIGHT = 3.0
NEAR_TARGET_M = .04
MIN_NEAR_FRAMES = 6


def label(dataset, output):
    columns = ("index", "episode_index", "frame_index", "action", "observation.state",
               "object_position.blue_cup", "object_position.pink_cup")
    data = pq.read_table(dataset / "data", columns=list(columns)).sort_by("index").to_pydict()
    frames = len(data["index"])
    if data["index"] != list(range(frames)):
        raise ValueError("Expected contiguous dataset indices.")
    episodes = np.asarray(data["episode_index"])
    blue, pink = (np.asarray(data[f"object_position.{cup}"]) for cup in ("blue_cup", "pink_cup"))
    pair = blue - pink
    closed = np.asarray(data["action"])[:, 7] < 0
    fingers = np.asarray(data["observation.state"])[:, 7:]
    geometry = (np.abs(pair[:, :2]) <= .02).all(axis=1) & (pair[:, 2] >= .08) & (pair[:, 2] <= .10)
    opened_stack = geometry & (fingers >= .035).all(axis=1)
    mask = np.zeros(frames, dtype=bool)
    entries = []
    for episode in np.unique(episodes):
        idx = np.flatnonzero(episodes == episode)
        start, end = int(idx[0]), int(idx[-1]) + 1
        if not np.array_equal(data["frame_index"][start:end], np.arange(end - start)):
            raise ValueError(f"Inconsistent episode frame indices in {episode}.")
        releases = np.flatnonzero(closed[start:end - 1] & ~closed[start + 1:end]) + start + 1
        backed = [int(release) for release in releases
                  if int(release) + 1 < end and opened_stack[release:end].sum() >= 30]
        if not backed:
            entries.append({"episode": int(episode), "weighted_frames": 0, "reason": "no_validated_release"})
            continue
        release = backed[-1]
        # A continuous hold links this approach to the final successful release.
        prior_open = np.flatnonzero(~closed[start:release])
        hold = start + int(prior_open[-1]) + 1 if prior_open.size else start
        slice_ = slice(hold, release)
        elevated = blue[slice_, 2] >= np.median(blue[start + 12:start + 24, 2]) + .03
        near = elevated & (pair[slice_, 2] >= .08) & (np.linalg.norm(pair[slice_, :2], axis=1) <= NEAR_TARGET_M)
        consecutive = np.convolve(near, np.ones(MIN_NEAR_FRAMES, dtype=int), mode="valid") if len(near) >= MIN_NEAR_FRAMES else []
        arrivals = np.flatnonzero(np.asarray(consecutive) == MIN_NEAR_FRAMES)
        if not arrivals.size:
            entries.append({"episode": int(episode), "weighted_frames": 0, "reason": "no_held_approach"})
            continue
        arrival = hold + int(arrivals[0])
        mask[arrival:end] = True
        entries.append({"episode": int(episode), "first_weighted_frame": arrival - start,
                        "release_frame": release - start, "weighted_frames": end - arrival})

    selected = int(mask.sum())
    if not 0 < selected < frames:
        raise ValueError("The placement sampler must preserve both placement and earlier frames.")
    eligible = sum(row["weighted_frames"] > 0 for row in entries)
    report = {"dataset": str(dataset.resolve()), "frames": frames, "episodes": len(entries),
              "episodes_weighted": eligible, "weighted_frames": selected, "frame_weight": PLACEMENT_WEIGHT,
              "uniform_probability": selected / frames,
              "weighted_probability": PLACEMENT_WEIGHT * selected / (frames + (PLACEMENT_WEIGHT - 1) * selected),
              "episodes_detail": entries}
    np.save(output / "placement-mask.npy", mask, allow_pickle=False)
    (output / "placement-labels.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({key: value for key, value in report.items() if key != "episodes_detail"})


class MatchedLightingDataset(torch.utils.data.Dataset):
    """Substitute both camera views from a verified, closely matched pose."""

    def __init__(self, dataset, path, excluded):
        self.dataset = dataset
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.alternatives = {int(i): tuple(donors) for i, donors in manifest["alternatives"].items()}
        if (Path(dataset.root) != Path(manifest["dataset"]) or len(dataset) != manifest["source_frames"]
                or manifest["horizon"] != 25 or not self.alternatives
                or manifest["pair_count"] != sum(map(len, self.alternatives.values()))):
            raise ValueError("The matched-lighting manifest does not describe this dataset.")
        for index, donors in self.alternatives.items():
            if not donors or any(not 0 <= frame < len(dataset) or excluded[frame] for frame in (index, *donors)):
                raise ValueError("Matched-lighting views must come from eligible training frames.")
        print(f"Matched lighting active: {len(self.alternatives)} anchors, 50% camera substitution", flush=True)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        donors = self.alternatives.get(index)
        if donors and torch.rand(()).item() < .5:
            replacement = self.dataset[donors[torch.randint(len(donors), ()).item()]]
            return {**sample, **{key: replacement[key] for key in ("observation.images.front", "observation.images.wrist")}}
        return sample


class TrainerTorch:
    """Replace the trainer module's one DataLoader construction, keeping torch intact elsewhere."""

    def __init__(self, mask_path, *, exclude=False, correction_weight=1.0, teacher_weight=1.0, descent_mask=None,
                 matched_lighting=None, grasp_replay_mask=None, recovery_focus=None, seated_release_mask=None,
                 additional_grasp_anchors=None, targeted_grasp_weights=None):
        from types import SimpleNamespace

        self.mask_path = mask_path
        self.exclude = exclude
        self.correction_weight = correction_weight
        self.teacher_weight = teacher_weight
        self.descent_mask = descent_mask
        self.matched_lighting = matched_lighting
        self.grasp_replay_mask = grasp_replay_mask
        self.recovery_focus = recovery_focus
        self.seated_release_mask = seated_release_mask
        self.additional_grasp_anchors = additional_grasp_anchors
        self.targeted_grasp_weights = targeted_grasp_weights
        self.utils = SimpleNamespace(data=SimpleNamespace(DataLoader=self.dataloader))

    def __getattr__(self, name):
        return getattr(torch, name)

    def dataloader(self, dataset, **kwargs):
        path = self.mask_path
        if self.exclude:
            report = json.loads(path.with_name("grasp-training-indices.json").read_text(encoding="utf-8"))
            # Older manifests record absolute paths. Published ones store just the folder name.
            recorded = Path(report["dataset"])
            root = Path(dataset.root).resolve()
            same_dataset = root == recorded or (
                path.resolve().parent == root / "meta" and recorded.name == root.name
            )
            mask = np.load(path, allow_pickle=False)
            if (mask.shape != (len(dataset),) or mask.dtype != np.bool_ or not same_dataset
                    or kwargs.get("sampler") is not None or not kwargs.get("shuffle")
                    or int(mask.sum()) != report["excluded_anchors"]):
                raise ValueError("Grasp detour exclusion does not match the original shuffled dataset.")
            if self.additional_grasp_anchors is not None:
                horizon = dataset.delta_indices["action"]
                mask, count = include_audited_grasp_anchors(dataset.root, mask, self.additional_grasp_anchors, horizon)
                print(f"Additional verified grasp windows active: {count}", flush=True)
            allowed = np.flatnonzero(~mask).tolist()
            generator = torch.Generator().manual_seed(42)
            if (self.correction_weight > 1 or self.descent_mask is not None or self.grasp_replay_mask is not None
                    or self.seated_release_mask is not None or self.targeted_grasp_weights is not None):
                if self.correction_weight > 1:
                    weights, count = correction_sampling_weights(dataset.root, mask, report, self.correction_weight)
                    print(f"Measured correction sampler active: {count}/{len(allowed)} eligible anchors "
                          f"at {self.correction_weight:g}x, without replacement", flush=True)
                else:
                    weights = np.where(mask, 0.0, 1.0)
                if self.descent_mask is not None:
                    weights, count = add_centered_descent_weights(dataset.root, mask, weights, self.descent_mask)
                    print(f"Centered descent sampler active: {count}/{len(allowed)} eligible anchors at 3x", flush=True)
                if self.grasp_replay_mask is not None:
                    weights, count, scale = add_grasp_replay_weights(dataset.root, mask, weights, self.grasp_replay_mask)
                    print(f"Grasp replay active: {count}/{len(allowed)} eligible anchors at {scale:g}x", flush=True)
                if self.recovery_focus is not None:
                    weights, count, scale = add_recovery_focus(dataset.root, mask, report, weights, self.recovery_focus)
                    print(f"Recovery focus active: {count}/{len(allowed)} measured anchors at an additional {scale:g}x",
                          flush=True)
                if self.seated_release_mask is not None:
                    weights, count = add_seated_release_weights(dataset.root, mask, weights, self.seated_release_mask)
                    print(f"Seated release sampler active: {count}/{len(allowed)} verified anchors "
                          "at an additional 3x", flush=True)
                if self.targeted_grasp_weights is not None:
                    weights, counts = add_targeted_grasp_weights(dataset.root, mask, weights,
                                                                self.targeted_grasp_weights, dataset.delta_indices["action"])
                    print(f"Targeted grasp sampler active: {counts}", flush=True)
                kwargs["sampler"] = torch.utils.data.WeightedRandomSampler(
                    torch.from_numpy(weights), len(allowed), replacement=False, generator=generator)
            elif self.teacher_weight > 1:
                weights, count = teacher_sampling_weights(dataset.root, mask, self.teacher_weight)
                kwargs["sampler"] = torch.utils.data.WeightedRandomSampler(
                    torch.from_numpy(weights), len(allowed), replacement=False, generator=generator)
                print(f"Teacher source sampler active: {count}/{len(allowed)} eligible anchors "
                      f"at {self.teacher_weight:g}x, without replacement", flush=True)
            else:
                kwargs["sampler"] = torch.utils.data.SubsetRandomSampler(allowed, generator=generator)
            kwargs["shuffle"] = False
            print(f"Grasp detour exclusion active: {len(dataset) - len(allowed)}/{len(dataset)} anchors excluded", flush=True)
            if self.matched_lighting is not None:
                dataset = MatchedLightingDataset(dataset, self.matched_lighting, mask)
            return torch.utils.data.DataLoader(dataset, **kwargs)
        report = json.loads(path.with_name("placement-labels.json").read_text(encoding="utf-8"))
        mask = np.load(path, allow_pickle=False)
        if (len(mask) != len(dataset) or mask.dtype != np.bool_ or Path(dataset.root) != Path(report["dataset"])
                or kwargs.get("sampler") is not None or not kwargs.get("shuffle")
                or int(mask.sum()) != report["weighted_frames"]):
            raise ValueError("Weighted indices do not match the original shuffled dataset.")
        weights = torch.from_numpy(np.where(mask, PLACEMENT_WEIGHT, 1.0))
        generator = torch.Generator().manual_seed(42)
        kwargs["sampler"] = torch.utils.data.WeightedRandomSampler(weights, len(dataset), replacement=True,
                                                                  generator=generator)
        kwargs["shuffle"] = False
        print(f"Placement weighted sampler active: {int(mask.sum())}/{len(mask)} anchors at {PLACEMENT_WEIGHT}x",
              flush=True)
        return torch.utils.data.DataLoader(dataset, **kwargs)


def measured_correction_mask(root, excluded, report, sources=None):
    table = pq.read_table(Path(root) / "data", columns=["index", "episode_index", "frame_index"]).sort_by("index")
    index, episode, frame = (np.asarray(table[name].to_pylist()) for name in ("index", "episode_index", "frame_index"))
    if not np.array_equal(index, np.arange(len(excluded))):
        raise ValueError("Correction anchors must index the same contiguous dataset.")
    correction = np.zeros(len(index), dtype=bool)
    for witness in report["witnesses"]:
        if sources is not None and witness["source"] not in sources:
            continue
        current = episode == report["base_episodes"] + witness["episode"]
        measured = current & (frame >= witness["offset_frame"]) & (frame <= witness["realigned_frame"])
        if measured.sum() != witness["realigned_frame"] - witness["offset_frame"] + 1:
            raise ValueError("A verified correction interval does not match its recorded frames.")
        correction |= measured
    if not correction.any() or (correction & excluded).any():
        raise ValueError("A measured correction is absent or overlaps excluded detours.")
    return correction


def correction_sampling_weights(root, excluded, report, weight):
    correction = measured_correction_mask(root, excluded, report)
    return np.where(excluded, 0.0, np.where(correction, weight, 1.0)), int(correction.sum())


def add_recovery_focus(root, excluded, report, weights, path):
    setting = json.loads(path.read_text(encoding="utf-8"))
    sources = set(setting["sources"])
    scale = float(setting["multiplier"])
    known = {row["source"] for row in report["witnesses"]}
    if Path(root) != Path(setting["dataset"]) or not sources or not sources <= known or not 1 < scale <= 24:
        raise ValueError("The recovery focus setting does not match the verified sources.")
    selected = measured_correction_mask(root, excluded, report, sources)
    count = int(selected.sum())
    if count != setting["eligible_correction_anchors"]:
        raise ValueError("The measured interval count differs from the recovery focus audit.")
    return np.where(selected, weights * scale, weights), count, scale


def teacher_sampling_weights(root, excluded, weight):
    root = Path(root)
    if root.name != "cup-stacking-v10-grasp-and-placement-152":
        raise ValueError("Teacher source weighting requires the audited v10 episode order.")
    table = pq.read_table(root / "data", columns=["index", "episode_index"]).sort_by("index")
    index, episode = (np.asarray(table[name].to_pylist()) for name in ("index", "episode_index"))
    if not np.array_equal(index, np.arange(len(excluded))) or not np.array_equal(np.unique(episode), np.arange(152)):
        raise ValueError("The v10 source boundaries do not match the verified episode index.")
    teacher = (episode >= 79) & ~excluded  # The first 79 episodes are the original v6 archive.
    return np.where(excluded, 0.0, np.where(teacher, weight, 1.0)), int(teacher.sum())


def read_eligible_anchor_mask(root, excluded, path):
    labels = np.load(path, allow_pickle=False)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (labels.shape != excluded.shape or labels.dtype != np.bool_ or Path(root) != Path(meta["dataset"])
            or int(labels.sum()) != meta["frames_labeled"] or (labels & excluded).any()):
        raise ValueError(f"The mask {path.name} does not match the eligible training anchors.")
    return labels, meta


def add_targeted_grasp_weights(root, excluded, weights, path, action_horizon):
    """Reweight verified clean approach and close windows without disturbing their source prefix."""
    report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    prefix = report["prefix_frames"]
    if (Path(root) != Path(report["dataset"]) or list(action_horizon) != list(range(report["horizon"]))
            or report["horizon"] != 100 or not 0 < prefix < len(excluded)):
        raise ValueError("The targeted grasp manifest does not match this dataset and horizon.")
    scales = np.ones(len(weights))
    counts = {}
    with np.load(path, allow_pickle=False) as masks:
        for region in ("approach", "close"):
            mask = masks[region]
            multiplier = report["weights"][region]
            count = int(mask.sum())
            if (mask.shape != excluded.shape or mask.dtype != np.bool_ or mask[:prefix].any()
                    or (mask & excluded).any() or np.any(scales[mask] != 1) or np.any(weights[mask] != 1)
                    or not count or count != report["counts"][region] or not 1 < multiplier <= 12):
                raise ValueError(f"Invalid targeted grasp region: {region}.")
            scales[mask] = multiplier
            counts[region] = {"anchors": count, "multiplier": multiplier}
    return weights * scales, counts


def include_audited_grasp_anchors(root, excluded, path, horizon):
    labels = np.load(path, allow_pickle=False)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    prefix = int(meta["prefix_frames"])
    count = int(labels.sum())
    if (labels.shape != excluded.shape or labels.dtype != np.bool_ or Path(root) != Path(meta["dataset"])
            or count != meta["frames_labeled"] or count == 0 or not 0 < prefix < len(labels)
            or labels[:prefix].any() or (labels & ~excluded).any()
            or list(horizon) != list(range(100)) or meta["horizon"] != 100
            or meta["last_label_before_sustained_lift_cm"] != 8):
        raise ValueError("The additional grasp windows do not match the audited dataset and 100-action horizon.")
    return excluded & ~labels, count


def add_centered_descent_weights(root, excluded, weights, path):
    labels, _ = read_eligible_anchor_mask(root, excluded, path)
    newly_weighted = int((labels & (weights < 3)).sum())
    return np.maximum(weights, np.where(labels, 3.0, 0.0)), newly_weighted


def add_seated_release_weights(root, excluded, weights, path):
    labels, meta = read_eligible_anchor_mask(root, excluded, path)
    if (meta["multiplier"] != 3 or meta["steps_before_open"] != [4, 18]
            or meta["required_held_seating_frames"] != 8 or not labels.any()):
        raise ValueError("Expected threefold sampling of audited stable seating and release windows.")
    return np.where(labels, weights * 3.0, weights), int(labels.sum())


def add_grasp_replay_weights(root, excluded, weights, path):
    labels = np.load(path, allow_pickle=False)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    scale = float(meta["selected"]["pre_lift_multiplier"])
    count = int(labels.sum())
    if (labels.shape != excluded.shape or labels.dtype != np.bool_ or Path(root) != Path(meta["dataset"])
            or count != meta["eligible_pre_lift_anchors"] or (labels & excluded).any()
            or not 0 < count < (~excluded).sum() or not 1 < scale <= 2):
        raise ValueError("The grasp replay mask does not match the eligible training anchors.")
    return np.where(labels, weights * scale, weights), count, scale


def extend_grasp_replay_mask(source, destination, source_mask, destination_mask):
    """Preserve the old grasp replay labels when verified post-lift episodes are appended."""
    source, destination = source.resolve(strict=True), destination.resolve(strict=True)
    old_detours = np.load(source / "meta/grasp-detour-mask.npy", allow_pickle=False)
    new_detours = np.load(destination / "meta/grasp-detour-mask.npy", allow_pickle=False)
    if len(new_detours) <= len(old_detours) or not np.array_equal(new_detours[:len(old_detours)], old_detours):
        raise ValueError("The destination did not preserve the previous detour mask.")
    old_replay = np.load(source_mask, allow_pickle=False)
    add_grasp_replay_weights(source, old_detours, np.ones(len(old_detours)), source_mask)
    columns = ["index", "episode_index", "action", "object_position.blue_cup"]
    table = pq.read_table(destination / "data", columns=columns,
                          filters=[("index", ">=", len(old_detours))]).sort_by("index")
    index, episode, action, blue = (np.asarray(table[name].to_pylist()) for name in columns)
    if not np.array_equal(index, np.arange(len(old_detours), len(new_detours))):
        raise ValueError("The additional episode frames are missing or noncontiguous.")
    for ids in np.split(np.arange(len(index)), np.flatnonzero(np.diff(episode)) + 1):
        z = blue[ids, 2]
        lifted = np.flatnonzero((action[ids, 7] < 0) & (np.arange(len(ids)) >= 24)
                                & (z > np.median(z[12:24]) + .03))
        eligible = np.flatnonzero(~new_detours[index[ids]])
        if not lifted.size or not eligible.size or eligible[0] < lifted[0]:
            raise ValueError("An additional episode has eligible samples before its demonstrated lift.")
    updated = np.pad(old_replay, (0, len(new_detours) - len(old_detours)), constant_values=False)
    prior = json.loads(source_mask.with_suffix(".json").read_text(encoding="utf-8"))
    report = {"dataset": str(destination), "eligible_pre_lift_anchors": int(updated.sum()),
              "appended_post_lift_episodes": int(len(np.unique(episode))),
              "selected": {"pre_lift_multiplier": prior["selected"]["pre_lift_multiplier"]}}
    np.save(destination_mask, updated, allow_pickle=False)
    destination_mask.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    label(args.dataset, args.output)
