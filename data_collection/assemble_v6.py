"""Merge the 30 verified additions and audit coverage from saved first frames."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from fill_relative_grid import coverage_report, starts_from_dataset
from fill_v6_quotas import HELDOUT_MARGIN_M, V6QuotaFill, cups_xy, max_cup_distance, resume_plan


def displacement_and_holdout(starts, heldout):
    signed_y = Counter()
    long_x = Counter()
    separations = []
    for row in starts:
        blue, pink = cups_xy(row)
        dx, dy = pink[0] - blue[0], pink[1] - blue[1]
        sign = "positive" if dy > 0 else "negative" if dy < 0 else "zero"
        signed_y[sign] += 1
        if dx >= 0.30:
            long_x[sign] += 1
        separations.append(min(max_cup_distance((blue, pink), start) for start in heldout))
    return {"delta_y_sign": dict(signed_y), "delta_x_at_least_30_cm_by_delta_y_sign": dict(long_x),
            "nearest_test_start_cm": round(100 * min(separations), 3)}


def assemble(base, state_machine_audit, collection, output):
    root = Path(__file__).resolve().parent
    os.environ["HF_HOME"] = str(root / "kit-local/cache/huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(root / "hf-ds")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    state_machine = json.loads(state_machine_audit.read_text(encoding="utf-8"))
    keyboard = [json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(collection.glob("kb-*.verification.json"))]
    attempts_path = state_machine_audit.with_name("attempts.jsonl")
    plan = resume_plan(base, attempts_path, collection)
    if plan.accepted != Counter(plan.quota):
        raise ValueError(f"Collection quotas incomplete: {plan.accepted} vs {plan.quota}")

    repos = [f"local/{base.name}", state_machine["dataset"], *(item["dataset"] for item in keyboard)]
    if len(set(repos)) != len(repos) or output.exists():
        raise ValueError("Expected distinct input datasets and an unused output directory.")
    sources = [base, *(root / "datasets" / repo for repo in repos[1:])]
    infos = [json.loads((path / "meta/info.json").read_text(encoding="utf-8")) for path in sources]
    if ([info["total_episodes"] for info in infos] != [49, state_machine["accepted"], *([1] * len(keyboard))]
            or state_machine["accepted"] + len(keyboard) != 30):
        raise ValueError("Verified sources do not contain exactly 30 extra demonstrations.")

    attempts = [json.loads(line) for line in attempts_path.read_text(encoding="utf-8").splitlines()[1:] if line]
    accepted = {row["attempt"]: row for row in attempts if row["accepted"]}
    baseline_plan = V6QuotaFill(base)
    for item in state_machine["episodes"]:
        profile = accepted[item["attempt"]]["profile"]
        if not baseline_plan.permits_save(profile, item["start"]):
            raise ValueError(f"State machine episode {item['episode']} missed its quota or matches a test start.")

    starts = [starts_from_dataset(path) for path in sources]
    full_starts = [sample for batch in starts for sample in batch]
    expected = coverage_report(full_starts)
    if expected["relative_missing"] or expected["light_below_two"] or expected["paired_outside"]:
        raise ValueError("Coverage or public-eval range check failed before merge.")
    for start in full_starts:
        if min(max_cup_distance(cups_xy(start), test) for test in plan.heldout) <= HELDOUT_MARGIN_M:
            raise ValueError("A saved starting position matches a held-out test.")
    aggregate_datasets(repos, f"local/{output.name}", roots=sources, aggr_root=output)
    dataset = LeRobotDataset(f"local/{output.name}", root=output, video_backend="pyav")
    assert dataset.num_episodes == 79 and dataset.num_frames == sum(info["total_frames"] for info in infos)
    actual = coverage_report(starts_from_dataset(output))
    assert actual == expected

    origins = []
    offset = 0
    for repo, info in zip(repos, infos, strict=True):
        end = offset + info["total_frames"]
        for index in (offset, end - 1):
            sample = dataset[index]
            for cam in ("front", "wrist"):
                image = sample[f"observation.images.{cam}"]
                assert tuple(image.shape) == (3, 480, 640) and float(image.std()) > 0.005
        origins.append({"source": repo, "episodes": info["total_episodes"], "frames": info["total_frames"],
                        "dataset_from_index": offset, "dataset_to_index": end})
        offset = end
    quota = {key if isinstance(key, str) else ",".join(map(str, key)): plan.accepted[key] for key in plan.quota}
    displacement = {"before": displacement_and_holdout(starts[0], plan.heldout),
                    "added": displacement_and_holdout(full_starts[len(starts[0]):], plan.heldout),
                    "final": displacement_and_holdout(full_starts, plan.heldout)}
    report = {"dataset": f"local/{output.name}", "episodes": dataset.num_episodes, "frames": dataset.num_frames,
              "fps": dataset.fps, "sources": origins, "quota": quota,
              "before": coverage_report(starts[0]), "state_machine": coverage_report(starts[0] + starts[1]),
              "final": actual, "displacement_and_holdout": displacement}
    (collection / "coverage-comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{output.name}: {dataset.num_episodes} episodes, {dataset.num_frames} frames")
    print("relative / pair / light:", actual["relative_covered"], actual["paired_covered"], actual["light_covered"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("state_machine_audit", type=Path)
    parser.add_argument("collection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assemble(args.base.resolve(strict=True), args.state_machine_audit.resolve(strict=True),
             args.collection.resolve(strict=True), args.output.resolve())
