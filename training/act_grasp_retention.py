"""Use a frozen ACT checkpoint to supervise pre-lift actions during training."""

from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy, OBS_IMAGES, OBS_STATE
from torch.nn import functional as F


def make_grasp_retention(checkpoint, mask_file):
    labels = np.load(mask_file, allow_pickle=False)
    if labels.ndim != 1 or labels.dtype != np.bool_ or not labels.any():
        raise ValueError("Grasp retention needs the verified one-dimensional pre-lift replay mask.")
    checkpoint = Path(checkpoint).resolve(strict=True)
    teacher = None
    eligible = None

    def loss(policy, batch):
        nonlocal teacher, eligible
        if "index" not in batch:
            raise ValueError("The ACT training batch is missing its recorded sample indices.")
        state = batch[OBS_STATE]
        indices = batch["index"].reshape(-1).long()
        if len(indices) != len(state) or torch.any(indices < 0) or torch.any(indices >= len(labels)):
            raise ValueError("The sample indices do not identify rows in the pre-lift replay mask.")
        if eligible is None:
            eligible = torch.as_tensor(labels, device=state.device)
        selected = eligible[indices]
        if not selected.any():
            return state.new_zeros(()), 0
        if teacher is None:
            config = PreTrainedConfig.from_pretrained(str(checkpoint), local_files_only=True)
            config.device = str(state.device)
            config.pretrained_backbone_weights = None
            teacher = ACTPolicy.from_pretrained(str(checkpoint), config=config, local_files_only=True)
            teacher.to(state.device).eval().requires_grad_(False)
            if (teacher.config.chunk_size != policy.config.chunk_size
                    or teacher.config.n_action_steps != policy.config.n_action_steps):
                raise ValueError("The grasp reference must use the same action chunk and execution window.")
        observations = {OBS_STATE: state[selected],
                        OBS_IMAGES: [camera[selected] for camera in batch[OBS_IMAGES]]}
        horizon = policy.config.n_action_steps
        with torch.no_grad():
            reference = teacher.model(observations)[0][:, :horizon]
        # Both policies use deployment mode, with all-zero latent and no dropout.
        training_flags = [(module, module.training) for module in policy.model.modules()]
        policy.model.eval()
        try:
            student = policy.model(observations)[0][:, :horizon]
        finally:
            for module, flag in training_flags:
                module.training = flag
        valid = ~batch["action_is_pad"][selected, :horizon]
        l1 = F.l1_loss(student, reference, reduction="none") * valid.unsqueeze(-1)
        return l1.sum() / (valid.sum().clamp_min(1) * student.shape[-1]), int(selected.sum())

    return loss
