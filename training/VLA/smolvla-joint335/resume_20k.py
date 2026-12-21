"""Resume SmolVLA with the terminal padding mask wired to its loss."""

import json
import math
import os
from pathlib import Path
import sys

import torch
from accelerate import Accelerator
from lerobot.configs.train import TrainPipelineConfig
from lerobot.scripts import lerobot_train
from torch.optim.lr_scheduler import LambdaLR


REPORT = Path(os.environ["PAI_SMOLVLA_REPORT"])
TARGET = int(os.environ["PAI_SMOLVLA_STEPS"])
START, WARMUP, PEAK, SOURCE_RUN = {
    20000: (4000, 300, 3e-5, "smolvla-joint335-batch4"),
    30000: (20000, 200, 1.5e-5, "smolvla-joint335-batch4-20k"),
}[TARGET]
FLOOR = 2.5e-6


def main():
    checkpoints = REPORT / "training/checkpoints"
    resume_path = REPORT.parent / SOURCE_RUN / f"training/checkpoints/{START:06d}"
    if START == 4000 and (checkpoints / "010000/training_state/training_step.json").is_file():
        resume_path = checkpoints / "010000"
    cfg_path = resume_path / "pretrained_model/train_config.json"
    initial_step = json.loads((resume_path / "training_state/training_step.json").read_text())["step"]
    assert START <= initial_step < TARGET
    cfg = TrainPipelineConfig.from_pretrained(cfg_path.parent)
    assert cfg.policy.type == "smolvla" and cfg.batch_size == 4 and cfg.seed == 42
    assert cfg.policy.n_action_steps == 25 and cfg.policy.chunk_size == 50
    metadata = json.loads((Path(cfg.dataset.root) / "meta/info.json").read_text(encoding="utf-8"))
    assert (metadata["total_episodes"], metadata["total_frames"], metadata["fps"]) == (335, 252008, 60)
    cfg.output_dir = REPORT / "training"
    cfg.steps = TARGET
    cfg.resume = True
    cfg.save_freq = 10000
    cfg.log_freq = 100
    cfg.num_workers = int(os.environ.get("PAI_SMOLVLA_WORKERS", "2"))
    cfg.scheduler = None

    report = dict(initial_step=initial_step, target_steps=TARGET, batch=cfg.batch_size, workers=cfg.num_workers,
                  warmup_updates=WARMUP, lr_floor=FLOOR, lr_peak=PEAK, base_checkpoint=str(resume_path),
                  padding_mask="action_is_pad -> actions_id_pad", mixed_precision="bf16")
    print(json.dumps(report), flush=True)
    (REPORT / f"resume-{initial_step}-settings.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")

    load_state = lerobot_train.load_training_state
    def restore_with_schedule(path, optimizer, _):
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        step, optimizer, _ = load_state(path, optimizer, None)
        if step != initial_step or not optimizer.state:
            raise ValueError("Saved update count or AdamW moments missing")
        for group in optimizer.param_groups:
            group["initial_lr"] = PEAK
        def lr_multiplier(update):
            if update < WARMUP:
                return (FLOOR + (PEAK-FLOOR) * update / WARMUP) / PEAK
            progress = min(1.0, (update-WARMUP) / (TARGET-START-WARMUP))
            return (FLOOR + (PEAK-FLOOR) * (1+math.cos(math.pi*progress))/2) / PEAK
        return step, optimizer, LambdaLR(optimizer, lr_multiplier, last_epoch=step-START-1)

    completed = initial_step
    update = lerobot_train.update_policy
    def masked_update(metrics, policy, batch, *args, **kwargs):
        nonlocal completed
        padding = batch["action_is_pad"]
        if padding.dtype != torch.bool or padding.shape != batch["action"].shape[:2]:
            raise ValueError("Unexpected SmolVLA action padding mask")
        metrics, details = update(metrics, policy, dict(batch, actions_id_pad=padding), *args, **kwargs)
        completed += 1
        if not math.isfinite(metrics.loss.val) or not math.isfinite(metrics.grad_norm.val):
            raise RuntimeError(f"Non-finite SmolVLA update {completed}")
        if completed == initial_step + 1 or completed % 50 == 0:
            with (REPORT / "updates.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(dict(step=completed, loss=metrics.loss.val, lr=metrics.lr.val,
                    masked_targets=padding.sum().item(), seconds=metrics.update_s.val,
                    reserved_peak_mib=round(torch.cuda.max_memory_reserved()/2**20, 1)))+"\n")
        return metrics, details

    update_last = lerobot_train.update_last_checkpoint
    def update_pointer(checkpoint):
        try:
            update_last(checkpoint)
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 1314):
                raise
            (checkpoint.parent / "last.txt").write_text(checkpoint.name+"\n", encoding="utf-8")

    lerobot_train.load_training_state = restore_with_schedule
    lerobot_train.update_policy = masked_update
    lerobot_train.update_last_checkpoint = update_pointer
    sys.argv = [sys.argv[0], f"--config_path={cfg_path}"]
    torch.cuda.reset_peak_memory_stats()
    lerobot_train.train(cfg, accelerator=Accelerator(mixed_precision="bf16", step_scheduler_with_optimizer=False))
    if completed != TARGET:
        raise RuntimeError(f"Expected {TARGET} updates, reached {completed}")
    final = dict(steps=completed, batch=cfg.batch_size,
                 allocated_peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1),
                 reserved_peak_mib=round(torch.cuda.max_memory_reserved()/2**20, 1))
    (REPORT / "training-complete.json").write_text(json.dumps(final, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
