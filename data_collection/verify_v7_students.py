"""Audit the two stock rollout logs and the v7 checkpoints they actually loaded."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from safetensors import safe_open

from fill_eval_grid import starts_from_dataset
from fill_v6_quotas import BENCHMARK, cups_xy, max_cup_distance


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fixed_cases():
    return {row["scenario"]: row for row in read_log(BENCHMARK)[1:]}


def same_case(row, case):
    if row["instruction"] != case["instruction"]:
        return False
    return all(abs(x - y) <= 1e-4 for field, assets in case["factors"].items()
               for name, values in assets.items()
               for x, y in zip(row["factors"][field][name], values, strict=True))


def verify(root, run):
    settings = read_json(run / "training-settings.json")
    coverage = read_json(run / "coverage-comparison.json")
    dataset = root / "datasets/local" / settings["dataset"]
    assert settings["episodes"] == coverage["episodes"] == 119
    assert settings["frames"] == coverage["frames"]
    frozen = fixed_cases()
    original = read_log(root / "../outputs/rollout/20261205-140648.jsonl")
    original = [(item["factors"], item["instruction"]) for item in original[1:]]
    train_starts = list(map(cups_xy, starts_from_dataset(dataset)))
    eval_sha = digest(root / "../eval/cup_stacking_eval.py")
    eval_dir = run / "stock-eval"
    by_policy, starts = {}, {}
    for name, horizon in (("act", 25), ("diffusion", 8)):
        policy_path = root / "outputs/train" / f"{name}-cup-{settings['run_tag']}" / "checkpoints"
        policy_path = policy_path / f"{settings['steps']:06d}" / "pretrained_model"
        tested = eval_dir / f"{name}-pretrained_model"
        weights = digest(policy_path / "model.safetensors")
        assert weights == digest(tested / "model.safetensors")
        with safe_open(tested / "model.safetensors", framework="np") as handle:
            assert handle.keys()
        config = read_json(policy_path / "train_config.json")
        assert config["steps"] == settings["steps"] and config["seed"] == 42 and config["batch_size"] == 4
        assert config["dataset"]["repo_id"] == f"local/{settings['dataset']}"
        assert config["policy"]["n_action_steps"] == horizon
        assert set(config["policy"]["input_features"]) == {
            "observation.state", "observation.images.front", "observation.images.wrist",
        }
        if name == "diffusion":
            assert config["policy"].get("resize_shape") is None
        train_log = (run / f"train-{name}.log").read_text(encoding="utf-8", errors="replace")
        assert "End of training" in train_log
        iterations = re.findall(rf"{settings['steps']}/{settings['steps']} \[([0-9:]+)<", train_log)
        losses = re.findall(r"loss:([\d.]+)", train_log)

        header, *episodes = read_log(eval_dir / f"{name}-rollouts.jsonl")
        assert Path(header["checkpoint"]).resolve() == tested.resolve()
        assert (header["eval_sha256"], header["seed"], header["num_envs"], header["episode_length_s"]) == (
            eval_sha, 2026, 1, 20,
        )
        assert [row["episode"] for row in episodes] == list(range(12))
        assert {row["status"] for row in episodes} <= {"succeeded", "failed"}
        counts = sum(row["status"] == "succeeded" for row in episodes)
        log = (eval_dir / f"{name}.log").read_text(encoding="utf-8", errors="replace")
        assert f"[{counts}/12]" in log and "Final success rate" in log
        assert "Local LeRobot policy is ready." in log and "Traceback (most recent call last)" not in log
        starts[name] = [(row["factors"], row["instruction"]) for row in episodes]
        gaps = [min(max_cup_distance(cups_xy(row["factors"]), old) for old in train_starts) for row in episodes]
        matches = [any(pair == seen for seen in starts[name]) for pair in original]
        fixed_results = {}
        pin_sha = digest(root / "fixed_course_cup_v7.py")
        for label, case in frozen.items():
            trial = next((row for row in episodes if same_case(row, case)), None)
            route = "stock_random"
            if trial is None:
                pinned_header, trial = read_log(eval_dir / f"{name}-{label}-rollouts.jsonl")
                assert pinned_header["eval_sha256"] == pin_sha
                assert Path(pinned_header["checkpoint"]).resolve() == tested.resolve()
                assert pinned_header["episode_length_s"] == header["episode_length_s"]
                assert same_case(trial, case), (name, label)
                route = "stock_pinned"
            assert trial["status"] in ("succeeded", "failed")
            fixed_results[label] = {"status": trial["status"], "route": route}
        by_policy[name] = {"weights_sha256": weights, "checkpoint": str(policy_path.relative_to(root)),
                           "training_duration": iterations[-1] if iterations else None,
                           "last_logged_train_loss": float(losses[-1]) if losses else None,
                           "n_action_steps": horizon, "trials": len(episodes), "successes": counts,
                           "original_stock_starts_reproduced": matches, "named_fixed_results": fixed_results,
                           "closest_training_start_cm": round(min(gaps) * 100, 3),
                           "near_training_starts_at_most_1p2cm": sum(gap <= .012 for gap in gaps)}
    report = {"training": settings, "stock_eval_sha256": eval_sha,
              "stock_rollout_sha256": digest(root / "../scripts/rollout.py"), "seed": 2026,
              "common_starts_across_models": sum(item in starts["diffusion"] for item in starts["act"]),
              "fixed_positions_reserved": list(frozen), "policies": by_policy}
    (run / "verified-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report, coverage


def write_project_log(root, run, report, coverage):
    settings = report["training"]
    results = report["policies"]
    rel = run.relative_to(root).as_posix()
    attempts = coverage["attempts"]
    accepted = coverage["teacher_episodes"]
    heading = "#### v7 資料與正式評估結果\n"
    lines = [
        heading,
        f"新版老師嘗試 {attempts} 次，通過並存下 {accepted} 筆（{accepted / attempts:.1%}），"
        f"合併後共 {coverage['episodes']} 筆、{coverage['frames']:,} 幀，取樣率 {coverage['fps']} Hz。"
        f"新增示範離最近保留開局 {coverage['teacher_nearest_reserved_cm']:.3f} cm，"
        f"最後一幀的最小手掌與藍杯高差為 {coverage['minimum_teacher_wrist_clearance_cm']:.3f} cm。",
        "",
        "| Coverage | v6 | 新增批次 | v7 |",
        "| --- | ---: | ---: | ---: |",
    ]
    groups = [coverage[label] for label in ("before", "added", "merged")]
    for title, key, total in (
        ("相對位移", "relative_covered", 16),
        ("兩杯絕對位置的配對", "paired_covered", 256),
        ("光強 × 色溫", "light_covered", 16),
    ):
        counts = [f"{group[key]}/{total}" for group in groups]
        lines.append(f"| {title} | {' | '.join(counts)} |")
    absolute = coverage["absolute_xy_cells"]
    for cup, title in (("blue_cup", "藍杯位置"), ("pink_cup", "粉杯位置")):
        counts = [f"{sum(bool(value) for value in absolute[label][cup].values())}/16"
                  for label in ("before", "added", "merged")]
        lines.append(f"| {title} | {' | '.join(counts)} |")
    merged, added = coverage["merged"], coverage["added"]
    failures = "、".join(f"{phase} {count} 次" for phase, count in coverage["unsaved_final_phases"].items())
    lines.extend([
        "",
        f"合併後每個相對位移格有 {min(merged['relative_counts'].values())}–{max(merged['relative_counts'].values())} 筆。"
        f"新增批次每個光照格有 {min(added['light_counts'].values())}–{max(added['light_counts'].values())} 筆，"
        f"合併後為 {min(merged['light_counts'].values())}–{max(merged['light_counts'].values())} 筆。"
        + (f"未通過存檔條件的最後階段為 {failures}。" if failures else ""),
        "",
        f"兩個模型各訓練 {settings['steps']:,} 步（{settings['epochs']:.3f} epoch），"
        f"batch size {settings['batch_size']}，seed {settings['seed']}。"
        "正式評估以課程原版腳本完成，每個模型 12 集。"
        f"兩個模型的正式評估中，共有 {report['common_starts_across_models']} 組杯位、光照與任務指令相同。",
        "",
        "| 模型 | 每次推論執行步數 | 訓練耗時 | 正式完整疊杯 | 保留五組完整疊杯 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name, title in (("act", "ACT"), ("diffusion", "Diffusion Policy")):
        result = results[name]
        trials = result["trials"]
        successes = result["successes"]
        fixed = result["named_fixed_results"]
        fixed_count = sum(case["status"] == "succeeded" for case in fixed.values())
        lines.append(
            f"| {title} | {result['n_action_steps']} | {result['training_duration'] or '見訓練日誌'} | "
            f"{successes}/{trials}（{successes / trials:.1%}） | {fixed_count}/{len(fixed)} |"
        )
    lines.extend([
        "",
        "保留五組若未在公開 eval 的抽樣中出現，使用相同課程腳本固定原杯位、光照和指令補測。"
        f" [資料驗證]({rel}/dataset-verification.json) · [Coverage]({rel}/coverage-comparison.json) "
        f"· [逐組評估摘要]({rel}/verified-results.json) · "
        f"[課程 coverage 報告](coverage/stores-eval-4x4/{settings['dataset']}/report.txt)",
        "",
        "",
    ])
    path = root / "PROJECT_LOG.md"
    log = path.read_text(encoding="utf-8")
    marker = "## Reproducibility\n"
    before, after = log.split(marker, maxsplit=1)
    before = before.split(heading, maxsplit=1)[0]
    path.write_text(before + "\n".join(lines) + marker + after, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--missing-fixed", action="store_true")
    parser.add_argument("--record-log", action="store_true")
    args = parser.parse_args()
    if args.missing_fixed:
        episodes = read_log(args.run)[1:]
        for name, case in fixed_cases().items():
            if not any(same_case(row, case) for row in episodes):
                print(name + "|" + case["instruction"])
    else:
        root, run = Path(__file__).resolve().parent, args.run.resolve()
        report, coverage = verify(root, run)
        if args.record_log:
            write_project_log(root, run, report, coverage)
