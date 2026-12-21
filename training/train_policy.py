"""Run the LeRobot trainer with a Windows-compatible checkpoint pointer fallback."""

import logging
import os
from pathlib import Path

from lerobot.scripts import lerobot_train


def make_gripper_transition_margin(stats_file, margin=.25, radius=5, *, dataset_action_stats=None):
    from functools import lru_cache

    from safetensors.torch import load_file
    import torch
    from torch.nn import functional as F

    if dataset_action_stats is None:
        stats = load_file(stats_file)
        mean, std = (stats[f"action.{key}"] for key in ("mean", "std"))
    else:
        mean, std = (torch.as_tensor(dataset_action_stats[key]) for key in ("mean", "std"))
    if mean.shape != (8,) or std.shape != (8,) or not torch.isfinite(mean[7]) or not torch.isfinite(std[7]) or std[7] <= 0:
        raise ValueError("Expected the retained action normalization for the eight ACT commands.")

    @lru_cache(maxsize=2)
    def grip_stats(device):
        return mean[7].to(device=device, dtype=torch.float32), std[7].to(device=device, dtype=torch.float32)

    def loss(predicted, target, valid, horizon):
        offset, scale = grip_stats(predicted.device)
        with torch.autocast(device_type=predicted.device.type, enabled=False):
            limit = min(horizon + radius, target.shape[1])
            label_open = target[:, :limit, 7].float() * scale + offset >= 0
            usable = valid[:, :limit]
            switches = torch.zeros_like(usable)
            switches[:, 1:] = (label_open[:, 1:] != label_open[:, :-1]) & usable[:, 1:] & usable[:, :-1]
            edge = F.max_pool1d(switches[:, None].float(), 2 * radius + 1, stride=1, padding=radius)[:, 0].bool()
            critical = edge[:, :horizon] & usable[:, :horizon]
            command = predicted[:, :horizon, 7].float() * scale + offset
            signed_command = torch.where(label_open[:, :horizon], command, -command)
            return (F.relu(margin - signed_command) * critical).sum() / critical.sum().clamp_min(1)

    return loss


def configure_act_loss(gripper_weight, tcp_weight=0.0, action_stats=None, gripper_margin_weight=0.0,
                       release_tcp_weight=0.0, grasp_retention=None, grasp_retention_weight=0.0,
                       *, dataset_action_stats=None):
    from lerobot.policies.act.modeling_act import ACTION, OBS_IMAGES, ACTPolicy
    from torch.nn import functional as F

    tcp_loss = None
    if tcp_weight or release_tcp_weight:
        from act_tcp_loss import make_tcp_loss

        tcp_loss = make_tcp_loss(action_stats, release_only=bool(release_tcp_weight))
    gripper_margin = (make_gripper_transition_margin(action_stats, dataset_action_stats=dataset_action_stats)
                      if gripper_margin_weight else None)

    def forward(policy, batch):
        if batch[ACTION].shape[-1] != 8:
            raise ValueError("Expected seven arm actions and one gripper action.")
        if policy.config.image_features:
            batch = dict(batch)
            batch[OBS_IMAGES] = [batch[key] for key in policy.config.image_features]

        predicted, (mu, log_variance) = policy.model(batch)
        errors = F.l1_loss(batch[ACTION], predicted, reduction="none")
        valid = ~batch["action_is_pad"]
        errors = errors * valid.unsqueeze(-1)
        arm_l1 = errors[..., :7].mean()
        gripper_l1 = errors[..., 7].mean()
        l1 = (7 * arm_l1 + gripper_weight * gripper_l1) / (7 + gripper_weight) if gripper_weight != 1 else errors.mean()
        metrics = {"l1_loss": l1.item(), "arm_l1_loss": arm_l1.item(), "gripper_l1_loss": gripper_l1.item()}
        loss = l1
        if tcp_loss is not None:
            endpoint_error = tcp_loss(predicted, batch[ACTION], valid, policy.config.n_action_steps)
            metrics["release_tcp_error_m" if release_tcp_weight else "tcp_error_m"] = endpoint_error.item()
            loss = loss + (release_tcp_weight or tcp_weight) * endpoint_error
        if gripper_margin is not None:
            margin_error = gripper_margin(predicted, batch[ACTION], valid, policy.config.n_action_steps)
            metrics["gripper_transition_margin"] = margin_error.item()
            loss = loss + gripper_margin_weight * margin_error
        if grasp_retention is not None:
            retention_error, early_samples = grasp_retention(policy, batch)
            metrics["grasp_retention_l1"] = retention_error.item()
            metrics["grasp_retention_samples"] = early_samples
            loss = loss + grasp_retention_weight * retention_error
        if not policy.config.use_vae:
            return loss, metrics

        kld = (-0.5 * (1 + log_variance - mu.square() - log_variance.exp())).sum(-1).mean()
        metrics["kld_loss"] = kld.item()
        return loss + kld * policy.config.kl_weight, metrics

    ACTPolicy.forward = forward
    if gripper_weight > 1:
        print(f"ACT gripper L1 weight: {gripper_weight:g} relative to each arm joint", flush=True)
    if tcp_weight:
        print(f"ACT TCP loss active: {tcp_weight:g} per meter, first execution window", flush=True)
    if release_tcp_weight:
        print(f"ACT release TCP loss active: {release_tcp_weight:g} per meter, first execution window "
              "within five steps of demonstrated opening", flush=True)
    if gripper_margin_weight:
        print(f"ACT gripper transition sign margin active: weight {gripper_margin_weight:g}, "
              "within five frames of demonstrated switches, first execution window", flush=True)
    if grasp_retention is not None:
        print(f"ACT grasp behavior retention active: weight {grasp_retention_weight:g}, "
              "first execution window on pre-lift replay rows", flush=True)


def configure_act_gripper_head_training():
    from lerobot.policies.act.modeling_act import ACTPolicy

    make_optimizer = lerobot_train.make_optimizer_and_scheduler

    def gripper_grad(gradient):
        result = gradient.clone()
        result[:7].zero_()
        return result

    def make_gripper_optimizer(config, policy):
        if not isinstance(policy, ACTPolicy) or config.resume or not config.use_policy_training_preset:
            raise ValueError("Gripper-head training requires initialized ACT with a fresh policy optimizer.")
        head = policy.model.action_head
        if head.out_features != 8 or head.bias is None:
            raise ValueError("Expected seven arm outputs followed by one gripper output.")
        policy.requires_grad_(False)
        head.requires_grad_(True)
        for parameter in head.parameters():
            parameter.register_hook(gripper_grad)
        # AdamW decay would move rows even when their data gradients are zero.
        policy.get_optim_params = lambda: [{"params": list(head.parameters()), "weight_decay": 0.0}]
        return make_optimizer(config, policy)

    lerobot_train.make_optimizer_and_scheduler = make_gripper_optimizer
    print("ACT gripper-head training active: only the eighth action row can update", flush=True)


def main(*, checkpoint_callback=None, use_dataset_gripper_stats=False):
    update_last = lerobot_train.update_last_checkpoint

    def write_last(checkpoint):
        try:
            update_last(checkpoint)
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 1314):
                raise
            (checkpoint.parent / "last.txt").write_text(checkpoint.name + "\n", encoding="utf-8")
            logging.info("Checkpoint is available at %s; Windows blocked the optional symlink.", checkpoint)
        if checkpoint_callback is not None:
            checkpoint_callback(checkpoint)

    lerobot_train.update_last_checkpoint = write_last
    if os.environ.get("PAI_KEEP_POLICY_NORMALIZATION") == "1":
        make_processors = lerobot_train.make_pre_post_processors

        def keep_checkpoint_statistics(*args, **kwargs):
            if kwargs.get("pretrained_path") is None:
                raise ValueError("Reusing normalization requires an initialization checkpoint.")
            kwargs["preprocessor_overrides"]["normalizer_processor"].pop("stats")
            kwargs["postprocessor_overrides"]["unnormalizer_processor"].pop("stats")
            return make_processors(*args, **kwargs)

        lerobot_train.make_pre_post_processors = keep_checkpoint_statistics
    mask = os.environ.get("PAI_PLACEMENT_SAMPLER")
    grasp_mask = os.environ.get("PAI_GRASP_DETOUR_MASK")
    correction_weight = float(os.environ.get("PAI_CORRECTION_WEIGHT", "1"))
    teacher_weight = float(os.environ.get("PAI_TEACHER_SOURCE_WEIGHT", "1"))
    descent_mask = os.environ.get("PAI_CENTERED_DESCENT_MASK")
    grasp_replay_mask = os.environ.get("PAI_GRASP_REPLAY_MASK")
    recovery_focus = os.environ.get("PAI_RECOVERY_FOCUS")
    seated_release_mask = os.environ.get("PAI_SEATED_RELEASE_MASK")
    additional_grasp_anchors = os.environ.get("PAI_ADDITIONAL_GRASP_ANCHORS")
    targeted_grasp_weights = os.environ.get("PAI_TARGETED_GRASP_WEIGHTS")
    matched_lighting = os.environ.get("PAI_MATCHED_LIGHTING")
    gripper_loss_weight = float(os.environ.get("PAI_ACT_GRIPPER_LOSS_WEIGHT", "1"))
    if not 1 <= gripper_loss_weight <= 10:
        raise ValueError("ACT gripper loss weight must be between 1 and 10.")
    tcp_weight = float(os.environ.get("PAI_ACT_TCP_WEIGHT", "0"))
    release_tcp_weight = float(os.environ.get("PAI_ACT_RELEASE_TCP_WEIGHT", "0"))
    gripper_margin_weight = float(os.environ.get("PAI_ACT_GRIPPER_MARGIN_WEIGHT", "0"))
    grasp_retention_weight = float(os.environ.get("PAI_ACT_GRASP_RETENTION_WEIGHT", "0"))
    grasp_reference = os.environ.get("PAI_ACT_GRASP_REFERENCE_CHECKPOINT")
    action_stats = os.environ.get("PAI_ACT_TCP_STATS")
    if os.environ.get("PAI_ACT_GRIPPER_HEAD_ONLY") == "1":
        if not gripper_margin_weight or os.environ.get("PAI_KEEP_POLICY_NORMALIZATION") != "1":
            raise ValueError("Gripper-head training requires retained normalization and transition supervision.")
        configure_act_gripper_head_training()
    if not 0 <= gripper_margin_weight <= 1:
        raise ValueError("The gripper transition margin weight must be between 0 and 1.")
    if not 0 <= grasp_retention_weight <= 4:
        raise ValueError("The grasp retention weight must be between 0 and 4.")
    if tcp_weight and release_tcp_weight:
        raise ValueError("Select either the full-window or release-window TCP loss.")
    if (tcp_weight or release_tcp_weight or (gripper_margin_weight and not use_dataset_gripper_stats)) and (
            not action_stats or os.environ.get("PAI_KEEP_POLICY_NORMALIZATION") != "1"):
        raise ValueError("The additional action losses need the initialization checkpoint's retained action statistics.")
    grasp_retention = None
    if grasp_retention_weight:
        if not (grasp_mask and grasp_replay_mask and grasp_reference and os.environ.get("PAI_KEEP_POLICY_NORMALIZATION") == "1"):
            raise ValueError("Grasp retention requires a verified replay mask and retained checkpoint normalization.")
        from act_grasp_retention import make_grasp_retention

        grasp_retention = make_grasp_retention(grasp_reference, grasp_replay_mask)
    if use_dataset_gripper_stats:
        if (not gripper_margin_weight or action_stats or tcp_weight or release_tcp_weight
                or grasp_retention is not None or os.environ.get("PAI_KEEP_POLICY_NORMALIZATION") == "1"):
            raise ValueError("Fresh dataset statistics support only ACT joint and gripper supervision.")
        make_processors = lerobot_train.make_pre_post_processors

        def use_training_statistics(**kwargs):
            if kwargs["pretrained_path"] is not None:
                raise ValueError("This ACT run needs fresh processors and dataset normalization.")
            configure_act_loss(gripper_loss_weight, gripper_margin_weight=gripper_margin_weight,
                               dataset_action_stats=kwargs["dataset_stats"]["action"])
            return make_processors(**kwargs)

        lerobot_train.make_pre_post_processors = use_training_statistics
    elif gripper_loss_weight > 1 or tcp_weight or release_tcp_weight or gripper_margin_weight or grasp_retention is not None:
        configure_act_loss(gripper_loss_weight, tcp_weight, action_stats, gripper_margin_weight, release_tcp_weight,
                           grasp_retention, grasp_retention_weight)
    if mask and grasp_mask:
        raise ValueError("Select one training sampler.")
    if (max(correction_weight, teacher_weight) > 1 or descent_mask or matched_lighting or grasp_replay_mask
            or seated_release_mask or additional_grasp_anchors or targeted_grasp_weights) and not grasp_mask:
        raise ValueError("Source or correction weighting requires the verified detour mask.")
    if (correction_weight > 1 or descent_mask or grasp_replay_mask or seated_release_mask
            or targeted_grasp_weights) and teacher_weight > 1:
        raise ValueError("Choose either teacher source weighting or correction window weighting.")
    if recovery_focus and (not grasp_mask or correction_weight <= 1):
        raise ValueError("Recovery focus requires the existing measured-correction sampler.")
    if mask or grasp_mask:
        from placement_sampler import TrainerTorch

        lerobot_train.torch = TrainerTorch(Path(mask or grasp_mask).resolve(strict=True), exclude=bool(grasp_mask),
                                          correction_weight=correction_weight, teacher_weight=teacher_weight,
                                          descent_mask=Path(descent_mask).resolve(strict=True) if descent_mask else None,
                                          grasp_replay_mask=Path(grasp_replay_mask).resolve(strict=True)
                                          if grasp_replay_mask else None,
                                          recovery_focus=Path(recovery_focus).resolve(strict=True) if recovery_focus else None,
                                          seated_release_mask=Path(seated_release_mask).resolve(strict=True)
                                          if seated_release_mask else None,
                                          additional_grasp_anchors=Path(additional_grasp_anchors).resolve(strict=True)
                                          if additional_grasp_anchors else None,
                                          targeted_grasp_weights=Path(targeted_grasp_weights).resolve(strict=True)
                                          if targeted_grasp_weights else None,
                                          matched_lighting=Path(matched_lighting).resolve(strict=True)
                                          if matched_lighting else None)
    lerobot_train.main()


if __name__ == "__main__":
    main()
