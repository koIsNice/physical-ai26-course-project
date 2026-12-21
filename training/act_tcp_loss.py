"""Training-only Cartesian supervision of the arm commands in a standard ACT checkpoint."""

from functools import lru_cache
from pathlib import Path

from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from compare_v6_grasps import URDF, franka_chain


def franka_tcp():
    chain = franka_chain(Path(__file__).resolve().parent / URDF)
    axes = [axis.tolist() for _, _, axis in chain if axis is not None]
    if axes != [[0., 0., 1.]] * 7:
        raise ValueError("The Franka TCP loss expects seven joints rotating about local Z.")

    @lru_cache(maxsize=2)
    def transforms(device):
        return [(torch.as_tensor(distance, dtype=torch.float32, device=device),
                 torch.as_tensor(rotation, dtype=torch.float32, device=device), axis is not None)
                for distance, rotation, axis in chain]

    def tcp(q):
        position = q.new_zeros((*q.shape[:-1], 3))
        rotation = torch.eye(3, dtype=q.dtype, device=q.device)
        joint = 0
        for distance, fixed, rotates in transforms(q.device):
            position = position + rotation @ distance
            rotation = rotation @ fixed
            if rotates:
                c, s = q[..., joint].cos(), q[..., joint].sin()
                z, o = torch.zeros_like(c), torch.ones_like(c)
                rz = torch.stack((c, -s, z, s, c, z, z, z, o), -1).reshape(*q.shape[:-1], 3, 3)
                rotation = rotation @ rz
                joint += 1
        return position + .1034 * rotation[..., :, 2]

    return tcp


def make_tcp_loss(stats_file, *, release_only=False):
    stats = load_file(stats_file)
    mean, std = (stats[f"action.{key}"] for key in ("mean", "std"))
    if mean.shape != (8,) or std.shape != (8,) or not torch.isfinite(mean).all() or not (std[:7] > 0).all():
        raise ValueError("Expected the original ACT checkpoint's action normalization tensors.")
    if release_only and (not torch.isfinite(std[7]) or std[7] <= 0):
        raise ValueError("Release supervision requires the retained gripper normalization.")
    grip_offset, grip_scale = mean[7].item(), std[7].item()
    tcp = franka_tcp()

    @lru_cache(maxsize=2)
    def arm_stats(device):
        return mean[:7].to(device=device, dtype=torch.float32), std[:7].to(device=device, dtype=torch.float32)

    def loss(predicted, target, valid, horizon):
        offset, scale = arm_stats(predicted.device)
        if release_only:
            limit = min(horizon + 5, target.shape[1])
            open_label = target[:, :limit, 7].float() * grip_scale + grip_offset >= 0
            before_and_after = valid[:, :limit - 1] & valid[:, 1:limit]
            releases = torch.zeros_like(open_label)
            releases[:, 1:] = ~open_label[:, :-1] & open_label[:, 1:] & before_and_after
            nearby_release = F.max_pool1d(releases[:, None].float(), 11, stride=1, padding=5)[:, 0].bool()
            valid = valid[:, :horizon] & nearby_release[:, :horizon]
        else:
            valid = valid[:, :horizon]
        with torch.autocast(device_type=predicted.device.type, enabled=False):
            arm_targets = torch.stack((predicted[:, :horizon, :7], target[:, :horizon, :7])).float()
            # Evaluate only commands that may execute before the next ACT prediction.
            points = tcp(arm_targets * scale + offset)
            distances = torch.linalg.vector_norm(points[0] - points[1], dim=-1)
            return (distances * valid).sum() / valid.sum().clamp_min(1)

    return loss
