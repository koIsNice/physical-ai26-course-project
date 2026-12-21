"""Resume the standard X-VLA checkpoint and record continuation metrics."""

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import torch
from accelerate import Accelerator
from lerobot.configs.train import TrainPipelineConfig
from lerobot.scripts import lerobot_train
from torch.optim.lr_scheduler import LambdaLR

REPORT = Path(__file__).resolve().parent
START, TARGET, WARMUP = 4000, 20000, 300
FLOOR, PEAK = 2.5e-6, 3e-5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def lr_multiplier(update):
    if update < WARMUP:
        return (FLOOR + (PEAK - FLOOR) * update / WARMUP) / PEAK
    progress = (update - WARMUP) / (TARGET - START - WARMUP)
    return (FLOOR + (PEAK - FLOOR) * (1 + math.cos(math.pi * progress)) / 2) / PEAK


def main(unfreeze_vision):
    started = perf_counter()
    checkpoints = REPORT / "training/checkpoints"
    source = REPORT.parent / "xvla-joint335/final/training/checkpoints/004000"
    intermediate = checkpoints / "010000"
    state = intermediate / "training_state"
    if all((state / name).is_file() for name in (
        "optimizer_state.safetensors", "rng_state.safetensors", "training_step.json", "scheduler_state.json"
    )):
        source = intermediate
    initial = read_json(source / "training_state/training_step.json")["step"]
    if initial not in (START, 10000):
        raise ValueError(f"Unexpected initial step {initial}")

    cfg_path = source / "pretrained_model/train_config.json"
    cfg = TrainPipelineConfig.from_pretrained(cfg_path.parent)
    policy = cfg.policy
    if (policy.type, cfg.batch_size, cfg.seed, cfg.num_workers, policy.chunk_size, policy.n_action_steps,
        policy.dtype, policy.freeze_vision_encoder, policy.freeze_language_encoder) != (
        "xvla", 4, 42, 2, 30, 30, "bfloat16", not (unfreeze_vision and initial != START), True
    ):
        raise ValueError("Unexpected X-VLA training configuration")
    info = read_json(Path(cfg.dataset.root) / "meta/info.json")
    if (info["total_episodes"], info["total_frames"], info["fps"]) != (335, 252008, 60):
        raise ValueError("Unexpected X-VLA dataset")
    cfg.output_dir = REPORT / "training"
    cfg.job_name = REPORT.name
    policy.freeze_vision_encoder = not unfreeze_vision
    cfg.steps = TARGET
    cfg.resume = True
    cfg.save_freq = 10000
    cfg.scheduler = None

    saved_groups = read_json(source / "training_state/optimizer_param_groups.json")
    base_lr = max(group["initial_lr"] for group in saved_groups)
    group_scales = {group["name"]: group["initial_lr"] / base_lr for group in saved_groups}
    settings = dict(source=str(source), initial_step=initial, target_steps=TARGET, batch=4,
        workers=cfg.num_workers, episodes=335, frames=252008, dtype=policy.dtype, seed=cfg.seed,
        warm_restart_updates=WARMUP, peak_lr=PEAK, floor_lr=FLOOR, lr_group_scales=group_scales,
        freeze_vision_encoder=policy.freeze_vision_encoder, freeze_language_encoder=True)
    write_json(REPORT / f"resume-{initial}-settings.json", settings)
    print(json.dumps(settings), flush=True)

    restore = lerobot_train.load_training_state
    make_optimizer = lerobot_train.make_optimizer_and_scheduler
    vision = set()

    def identify_vision(config, model):
        optimizer, scheduler = make_optimizer(config, model)
        vision.update(model.model.vlm.vision_tower.parameters())
        vlm = next(group for group in optimizer.param_groups if group["name"] == "vlm")
        if not vision or not vision.issubset(vlm["params"]):
            raise ValueError("Unfrozen vision parameters must be in the stock VLM group")
        print(f"Unfrozen vision: {len(vision)} tensors, {sum(p.numel() for p in vision):,} parameters",
              flush=True)
        return optimizer, scheduler

    def restore_with_schedule(path, optimizer, _):
        # Load the frozen checkpoint against its original parameter order, then
        # reattach the vision tensors so AdamW creates their moments lazily.
        expanding = unfreeze_vision and initial == START
        full_groups = {group["name"]: group["params"] for group in optimizer.param_groups}
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
            if expanding:
                group["params"] = [param for param in group["params"] if param not in vision]
        if [(group["name"], len(group["params"])) for group in optimizer.param_groups] != [
            (group["name"], len(group["params"])) for group in saved_groups
        ]:
            raise ValueError("Optimizer group layout differs from the source checkpoint")
        step, optimizer, _ = restore(path, optimizer, None)
        if step != initial or not optimizer.state:
            raise ValueError("Checkpoint update count or AdamW moments missing")
        old_rates = [group["lr"] for group in optimizer.param_groups]
        for group in optimizer.param_groups:
            group["params"] = full_groups[group["name"]]
            group["initial_lr"] = PEAK * group_scales[group["name"]]
        if expanding and vision.intersection(optimizer.state):
            raise ValueError("Vision parameters unexpectedly received old optimizer moments")
        scheduler = LambdaLR(optimizer, lr_multiplier, last_epoch=step - START - 1)
        if not all(math.isclose(old, new, rel_tol=1e-6)
                   for old, new in zip(old_rates, scheduler.get_last_lr(), strict=True)):
            raise ValueError("Resumed learning rates differ from checkpoint")
        print(f"Restored AdamW and RNG at update {step}; optimizer state entries: {len(optimizer.state)}",
              flush=True)
        return step, optimizer, scheduler

    make_processors = lerobot_train.make_pre_post_processors

    def with_course_output_dtype(*args, **kwargs):
        kwargs["postprocessor_overrides"]["device_processor"] = {"device": "cpu", "float_dtype": "float32"}
        return make_processors(*args, **kwargs)

    update_pointer = lerobot_train.update_last_checkpoint

    def update_windows_pointer(checkpoint):
        try:
            update_pointer(checkpoint)
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 1314):
                raise
            (checkpoint.parent / "last.txt").write_text(checkpoint.name + "\n", encoding="utf-8")

    stock_update = lerobot_train.update_policy
    completed = initial
    max_device_mib = 0.0

    def update(*args, **kwargs):
        nonlocal completed, max_device_mib
        metrics, details = stock_update(*args, **kwargs)
        completed += 1
        if not math.isfinite(metrics.loss.val) or not math.isfinite(metrics.grad_norm.val):
            raise RuntimeError(f"Nonfinite X-VLA update {completed}")
        if completed == initial + 1 or completed % 25 == 0:
            free, total = torch.cuda.mem_get_info()
            used = (total - free) / 2**20
            max_device_mib = max(max_device_mib, used)
            with (REPORT / "updates.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(dict(step=completed, loss=metrics.loss.val,
                    grad_norm=metrics.grad_norm.val, lr=metrics.lr.val, update_s=metrics.update_s.val,
                    elapsed_s=round(perf_counter() - started, 2), device_used_mib=round(used, 1))) + "\n")
        return metrics, details

    if unfreeze_vision:
        lerobot_train.make_optimizer_and_scheduler = identify_vision
    lerobot_train.load_training_state = restore_with_schedule
    lerobot_train.make_pre_post_processors = with_course_output_dtype
    lerobot_train.update_last_checkpoint = update_windows_pointer
    lerobot_train.update_policy = update
    sys.argv = [sys.argv[0], f"--config_path={cfg_path}"]
    torch.cuda.reset_peak_memory_stats()
    lerobot_train.train(cfg, accelerator=Accelerator(mixed_precision="bf16", step_scheduler_with_optimizer=False))

    final_dir = checkpoints / f"{TARGET:06d}"
    checkpoint = final_dir / "pretrained_model"
    model = read_json(checkpoint / "config.json")
    post = read_json(checkpoint / "policy_postprocessor.json")
    dtype = next(step["config"]["float_dtype"] for step in post["steps"]
                 if step.get("registry_name") == "device_processor")
    if (completed != TARGET or read_json(final_dir / "training_state/training_step.json")["step"] != TARGET
            or model["type"] != "xvla" or model["output_features"]["action"]["shape"] != [8]
            or model["freeze_vision_encoder"] != (not unfreeze_vision) or not model["freeze_language_encoder"]
            or dtype != "float32" or not (checkpoint / "model.safetensors").is_file()):
        raise RuntimeError("Expected a complete standard X-VLA checkpoint")
    result = dict(steps=completed, start=initial, batch=4, checkpoint=str(checkpoint),
        seconds=round(perf_counter() - started, 2),
        allocated_peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        reserved_peak_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1),
        max_sampled_device_mib=round(max_device_mib, 1))
    write_json(REPORT / "training-complete.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unfreeze-vision", action="store_true")
    args = parser.parse_args()
    if args.unfreeze_vision:
        REPORT = REPORT.parent / "xvla-joint335-20k-vision"
        REPORT.mkdir(exist_ok=True)
    main(args.unfreeze_vision)
