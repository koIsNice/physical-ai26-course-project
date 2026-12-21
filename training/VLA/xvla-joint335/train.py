"""Train a stock LeRobot X-VLA checkpoint and measure CUDA memory."""

import argparse
import json
import math
from pathlib import Path
import sys

import torch
from accelerate import Accelerator
from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.scripts import lerobot_train

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
DATASET = ROOT / "datasets/local/cup-stacking-v18-joint256-verified"
BASE = REPORT / "base"
PILOT_STEPS = 20
TRAIN_STEPS = 4000


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")


def run(batch, pilot):
    steps = PILOT_STEPS if pilot else TRAIN_STEPS
    output = REPORT / (f"pilot-batch{batch}" if pilot else "final")
    label = output.name
    report_path = REPORT / f"{output.name}-metrics.json"
    if report_path.exists():
        existing = json.loads(report_path.read_text())
        if (existing["batch"], existing["steps"]) == (batch, steps):
            return
        raise ValueError(f"Different training result already exists at {report_path}")
    info = json.loads((DATASET / "meta/info.json").read_text(encoding="utf-8"))
    if (info["total_episodes"], info["total_frames"], info["fps"]) != (335,252008,60):
        raise ValueError("Unexpected dataset for X-VLA")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("X-VLA expects CUDA and native BF16")

    policy = PreTrainedConfig.from_pretrained(BASE)
    policy.pretrained_path = BASE
    policy.input_features = {
        "observation.state": PolicyFeature(FeatureType.STATE,(9,)),
        "observation.images.front": PolicyFeature(FeatureType.VISUAL,(3,480,640)),
        "observation.images.wrist": PolicyFeature(FeatureType.VISUAL,(3,480,640)),
    }
    policy.output_features = {"action": PolicyFeature(FeatureType.ACTION, (8,))}
    policy.empty_cameras = 1
    policy.action_mode = "auto"
    policy.dtype = "bfloat16"
    policy.freeze_vision_encoder = True
    policy.freeze_language_encoder = True
    policy.train_policy_transformer = True
    policy.train_soft_prompts = True
    policy.push_to_hub = False
    policy.scheduler_warmup_steps = 200
    policy.scheduler_decay_steps = TRAIN_STEPS
    assert policy.n_action_steps == policy.chunk_size == 30 and policy.tokenizer_name == "facebook/bart-large"
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=f"local/{DATASET.name}", root=str(DATASET), video_backend="pyav"),
        policy=policy, output_dir=output / "training", job_name=f"xvla-joint335-{label}",
        seed=42, batch_size=batch, num_workers=2, steps=steps, eval_freq=0,
        log_freq=5 if pilot else 100, save_freq=steps,
    )

    # Use the same learning-rate schedule in each pilot that will be used in
    # the full run. The 20-step process exits before modifying the base weights.
    make_schedule = lerobot_train.make_optimizer_and_scheduler
    def make_optimizer(config, model):
        config.steps = TRAIN_STEPS
        try:
            return make_schedule(config, model)
        finally:
            config.steps = steps

    make_processors = lerobot_train.make_pre_post_processors
    def with_course_output_dtype(*args, **kwargs):
        kwargs["postprocessor_overrides"]["device_processor"] = {"device": "cpu", "float_dtype": "float32"}
        return make_processors(*args, **kwargs)

    saved_last = lerobot_train.update_last_checkpoint
    def update_pointer(checkpoint):
        try:
            saved_last(checkpoint)
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 1314):
                raise
            (checkpoint.parent / "last.txt").write_text(checkpoint.name+"\n", encoding="utf-8")

    vanilla_update = lerobot_train.update_policy
    count = 0
    max_sampled = 0.0
    def update(*args, **kwargs):
        nonlocal count, max_sampled
        metrics, details = vanilla_update(*args, **kwargs)
        count += 1
        if not math.isfinite(metrics.loss.val) or not math.isfinite(metrics.grad_norm.val):
            raise RuntimeError(f"Nonfinite X-VLA update {count}")
        if pilot or count == 1 or count % 25 == 0:
            free, total = torch.cuda.mem_get_info()
            sampled = (total-free)/2**20
            max_sampled = max(max_sampled, sampled)
            with (REPORT / f"{output.name}-updates.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(dict(step=count, loss=metrics.loss.val, seconds=metrics.update_s.val,
                    reserved_peak_mib=round(torch.cuda.max_memory_reserved()/2**20, 1),
                    device_used_mib=round(sampled,1)))+"\n")
        return metrics, details

    lerobot_train.make_optimizer_and_scheduler = make_optimizer
    lerobot_train.make_pre_post_processors = with_course_output_dtype
    lerobot_train.update_last_checkpoint = update_pointer
    lerobot_train.update_policy = update
    torch.cuda.reset_peak_memory_stats()
    lerobot_train.train(cfg, accelerator=Accelerator(mixed_precision="bf16", step_scheduler_with_optimizer=False))
    checkpoint = output / f"training/checkpoints/{steps:06d}/pretrained_model"
    model_cfg = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if (count != steps or model_cfg["type"] != "xvla" or model_cfg["output_features"]["action"]["shape"] != [8]
            or not (checkpoint / "model.safetensors").is_file()):
        raise RuntimeError("Expected a complete standard X-VLA checkpoint with eight output commands")
    facts = dict(batch=batch, steps=count, checkpoint=str(checkpoint),
                 peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
                 peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,1),
                 max_sampled_device_used_mib=round(max_sampled,1))
    write_json(report_path, facts)
    print(json.dumps(facts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=(2,4), required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    run(args.batch, args.pilot)
