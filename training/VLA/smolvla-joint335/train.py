"""Fine-tune the pinned SmolVLA checkpoint and measure training VRAM."""

import json
import math
import os
import sys
from pathlib import Path

import torch
from accelerate import Accelerator
from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.scripts import lerobot_train

ASSETS = Path(__file__).resolve().parent
REPORT = Path(os.environ["PAI_SMOLVLA_REPORT"])
ROOT = ASSETS.parents[2]
DATASET = ROOT / "datasets/local/cup-stacking-v18-joint256-verified"
STEPS = 4000
PILOT_STEPS = 20
BATCH = int(os.environ["PAI_SMOLVLA_BATCH"])


def write_json(name, data):
    (REPORT / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    metadata = json.loads((DATASET / "meta/info.json").read_text(encoding="utf-8"))
    if (metadata["total_episodes"], metadata["total_frames"], metadata["fps"]) != (335, 252008, 60):
        raise ValueError("Expected the verified 335-episode dataset")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected CUDA with BF16 support")
    policy = PreTrainedConfig.from_pretrained(ASSETS / "base")
    policy.pretrained_path = ASSETS / "base"
    policy.vlm_model_name = str(ASSETS / "vlm")
    policy.input_features = {
        "observation.state": PolicyFeature(FeatureType.STATE, (9,)),
        "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
        "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
    }
    policy.output_features = {"action": PolicyFeature(FeatureType.ACTION, (8,))}
    policy.push_to_hub = False
    policy.n_action_steps = 25
    policy.scheduler_warmup_steps = 200
    policy.scheduler_decay_steps = STEPS
    assert policy.freeze_vision_encoder and policy.train_expert_only and policy.load_vlm_weights
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=f"local/{DATASET.name}", root=str(DATASET), video_backend="pyav"),
        policy=policy, output_dir=REPORT / "training", job_name="smolvla-joint335",
        seed=42, batch_size=BATCH, num_workers=0, steps=STEPS, eval_freq=0, log_freq=50, save_freq=2000,
    )

    make_processors = lerobot_train.make_pre_post_processors
    def use_local_tokenizer(*args, **kwargs):
        kwargs["preprocessor_overrides"]["tokenizer_processor"] = {"tokenizer_name": policy.vlm_model_name}
        return make_processors(*args, **kwargs)

    update = lerobot_train.update_policy
    completed = 0
    def track_updates(*args, **kwargs):
        nonlocal completed
        metrics, details = update(*args, **kwargs)
        completed += 1
        loss, grad_norm = metrics.loss.val, metrics.grad_norm.val
        if not math.isfinite(loss) or not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite loss or gradient at update {completed}")
        if completed <= PILOT_STEPS or completed % 50 == 0:
            free, total = torch.cuda.mem_get_info()
            with (REPORT / "updates.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(dict(step=completed, loss=loss, seconds=metrics.update_s.val,
                                          allocated_peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                                          reserved_peak_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1),
                                          device_used_mib=round((total-free) / 2**20, 1))) + "\n")
        if completed == PILOT_STEPS:
            rows = [json.loads(line) for line in (REPORT / "updates.jsonl").read_text().splitlines()]
            assert len(rows) == PILOT_STEPS
            pilot = dict(batch=BATCH, steps=completed, allocated_peak_mib=rows[-1]["allocated_peak_mib"],
                         reserved_peak_mib=rows[-1]["reserved_peak_mib"],
                         maximum_sampled_device_used_mib=max(row["device_used_mib"] for row in rows))
            write_json("pilot.json", pilot)
            print(f"Batch-{BATCH} pilot passed: {pilot}; continuing to {STEPS} updates", flush=True)
        return metrics, details

    update_last = lerobot_train.update_last_checkpoint
    def update_checkpoint_pointer(checkpoint):
        try:
            update_last(checkpoint)
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 1314):
                raise
            (checkpoint.parent / "last.txt").write_text(checkpoint.name + "\n", encoding="utf-8")

    lerobot_train.make_pre_post_processors = use_local_tokenizer
    lerobot_train.update_policy = track_updates
    lerobot_train.update_last_checkpoint = update_checkpoint_pointer
    torch.cuda.reset_peak_memory_stats()
    lerobot_train.train(cfg, accelerator=Accelerator(mixed_precision="bf16", step_scheduler_with_optimizer=False))
    if completed != STEPS:
        raise RuntimeError(f"Expected {STEPS} completed updates, got {completed}")
    write_json("training-complete.json", dict(steps=completed, batch=BATCH,
               allocated_peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
               reserved_peak_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1)))


if __name__ == "__main__":
    sys.argv = sys.argv[:1]
    main()
