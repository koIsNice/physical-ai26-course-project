"""Matched ACT fine-tuning with causal observation history."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch import nn


STATE = "observation.state"
CAMERAS = ("observation.images.wrist", "observation.images.front")
OBSERVATIONS = (STATE, *CAMERAS)
FPS = 60
DEFAULT_INTERVAL = 6


def expand_inputs(policy, frames=2):
    """Start with the original policy function by zeroing the added weights."""
    model = policy.model
    conv = model.backbone.conv1
    expanded = nn.Conv2d(
        frames * conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
        conv.padding, conv.dilation, bias=False, device=conv.weight.device,
        dtype=conv.weight.dtype,
    )
    with torch.no_grad():
        expanded.weight.zero_()
        expanded.weight[:, :conv.in_channels].copy_(conv.weight)
    model.backbone.conv1 = expanded
    for name in ("encoder_robot_state_input_proj", "vae_encoder_robot_state_input_proj"):
        layer = getattr(model, name)
        expanded = nn.Linear(frames * layer.in_features, layer.out_features,
                             device=layer.weight.device, dtype=layer.weight.dtype)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :layer.in_features].copy_(layer.weight)
            expanded.bias.copy_(layer.bias)
        setattr(model, name, expanded)


def stack_observations(current, *earlier):
    return {**current, **{
        key: torch.cat((current[key], *(frame[key] for frame in earlier)), dim=1) for key in OBSERVATIONS
    }}


def install_rollout(rollout, template):
    from safetensors.torch import load_model

    class FrameStackPolicy(rollout.LeRobotSyncPolicy):
        def __init__(self, policy_type, pretrained_name_or_path, *args, **kwargs):
            checkpoint = Path(pretrained_name_or_path)
            metadata = json.loads((checkpoint / "frame_stack.json").read_text(encoding="utf-8"))
            offsets = metadata.get("offsets_steps", [0, metadata["delay_steps"]])
            if (policy_type != "act" or metadata["fps"] != FPS or offsets[0] != 0
                    or len(offsets) != metadata["frames"] or len(offsets) < 2
                    or sorted(set(offsets)) != offsets or offsets[-1] != metadata["delay_steps"]):
                raise ValueError("Invalid frame history in ACT checkpoint.")
            self.past_offsets = offsets[1:]
            self.history = deque(maxlen=offsets[-1] + 1)
            super().__init__(policy_type, str(template), *args, **kwargs)
            policy_device = next(self.policy.parameters()).device
            cuda_devices = [policy_device] if policy_device.type == "cuda" else []
            # The simulator uses the same device RNG for later natural resets.
            with torch.random.fork_rng(devices=cuda_devices):
                expand_inputs(self.policy, len(offsets))
            load_model(self.policy, checkpoint / "model.safetensors", strict=True)
            self.policy.eval()
            print(f"[FrameStack] Checkpoint {checkpoint}, observation offsets {offsets}", flush=True)

        def reset(self):
            self.history.clear()
            super().reset()

        def _predict_lerobot_actions(self, observation):
            self.history.append({key: observation[key] for key in OBSERVATIONS})
            if not self.policy._action_queue:
                earlier = [self.history[max(0, len(self.history) - 1 - lag)] for lag in self.past_offsets]
                observation = stack_observations(observation, *earlier)
            return super()._predict_lerobot_actions(observation)

    rollout.LeRobotSyncPolicy = FrameStackPolicy


def train(args):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    device = "cuda"
    config = PreTrainedConfig.from_pretrained(str(args.origin), local_files_only=True)
    config.device = device
    config.pretrained_backbone_weights = None
    config.optimizer_lr = config.optimizer_lr_backbone = args.lr
    policy = ACTPolicy.from_pretrained(str(args.origin), config=config, local_files_only=True)
    device_override = {"device_processor": {"device": device}}
    normalize, _ = make_pre_post_processors(config, pretrained_path=str(args.origin),
                                            preprocessor_overrides=device_override)
    offsets = [index * args.frame_interval for index in range(args.frames)]
    dataset = LeRobotDataset(
        f"local/{args.dataset.name}", root=args.dataset, video_backend="pyav",
        delta_timestamps={
            **{key: [-lag / FPS for lag in reversed(offsets)] for key in OBSERVATIONS},
            "action": [index / FPS for index in range(config.chunk_size)],
        },
    )
    if dataset.fps != FPS or config.n_action_steps != 25 or tuple(config.image_features) != CAMERAS:
        raise ValueError("Unexpected ACT input or control cadence.")
    indices = torch.randint(len(dataset), (args.steps * args.batch,),
                            generator=torch.Generator().manual_seed(args.seed))
    first_row = dataset[0]
    if any(not torch.equal(first_row[key], first_row[key][-1:].expand_as(first_row[key]))
           or first_row[f"{key}_is_pad"].tolist() != [True] * (args.frames - 1) + [False]
           for key in OBSERVATIONS):
        raise ValueError("The first observation must pad its own episode history.")
    del first_row
    decoder = torch.utils.data.DataLoader(dataset, sampler=indices.tolist(), batch_size=args.batch,
                                          num_workers=args.workers, pin_memory=False,
                                          generator=torch.Generator().manual_seed(args.seed))

    policy.to(device)
    if args.frames > 1:
        expand_inputs(policy, args.frames)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy.train()
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=args.lr,
                                  weight_decay=config.optimizer_weight_decay)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with (args.output / "steps.jsonl").open("w", encoding="utf-8") as log:
        for step, raw in enumerate(decoder, 1):
            current = normalize({**raw, **{key: raw[key][:, -1].contiguous() for key in OBSERVATIONS}})
            if args.frames > 1:
                earlier = [normalize({key: raw[key][:, index].contiguous() for key in OBSERVATIONS})
                           for index in reversed(range(args.frames - 1))]
                current = stack_observations(current, *earlier)
            loss, metrics = policy(current)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at step {step}.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            optimizer.step()
            log.write(json.dumps({"step": step, **metrics}) + "\n")
            if step == 1 or step % 25 == 0 or step == args.steps:
                log.flush()
                print(f"{args.frames}F step {step}/{args.steps} at {time.monotonic()-started:.0f}s {metrics}", flush=True)
    checkpoint = args.output / "pretrained_model"
    policy.save_pretrained(checkpoint)
    for path in args.origin.glob("policy_*processor*"):
        shutil.copy2(path, checkpoint / path.name)
    metadata = {
        "frames": args.frames, "delay_steps": offsets[-1], "offsets_steps": offsets, "fps": FPS,
        "origin": str(args.origin), "dataset": str(args.dataset), "episodes": dataset.num_episodes,
        "dataset_frames": len(dataset), "steps": args.steps, "batch": args.batch, "lr": args.lr,
        "order": ["current", *(f"t-{lag}" for lag in offsets[1:])],
        "seed": args.seed, "indices_sha256": hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
        "peak_torch_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
        "seconds": round(time.monotonic() - started),
    }
    (checkpoint / "frame_stack.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("origin", "dataset", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--frames", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--frame-interval", type=int, default=DEFAULT_INTERVAL)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-6)
    args = parser.parse_args()
    if args.frame_interval < 1:
        parser.error("--frame-interval must be positive")
    train(args)
