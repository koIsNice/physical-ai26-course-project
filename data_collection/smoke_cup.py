"""Check the course's actual Cup Stacking scene, joint control and RGB observations."""

import json
from datetime import datetime
import os
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parent
TASK = "HCIS-CupStacking-SingleArm-v0"


def run() -> None:
    # Pass the path as an argv element so a relocated project can contain spaces.
    render_gpu = int(os.environ.get("PAI_RENDER_GPU", "1"))
    sys.argv.extend([
        "--portable-root", str(ROOT / "kit-local"), "--/app/vulkan=false",
        f"--/renderer/activeGpu={render_gpu}",
    ])
    app = AppLauncher(headless=True, enable_cameras=True, device="cuda:0", multi_gpu=False).app
    env = None
    try:
        import gymnasium as gym
        import numpy as np
        from PIL import Image
        import torch
        import omni.usd
        import simulator.tasks  # registers the course's Gym task ID
        from simulator.tasks.cup_stacking.cup_stacking_env_cfg import CupStackingEnvCfg

        config = CupStackingEnvCfg()
        config.scene.num_envs = 1
        config.sim.device = "cuda:0"
        config.seed = 42
        config.use_joint_position_actions()
        config.recorders = None

        env = gym.make(TASK, cfg=config)
        raw_env = env.unwrapped
        observations, _ = env.reset()
        stage = omni.usd.get_context().get_stage()
        prims = (
            "Scene", "Scene/blue_cup", "Scene/pink_cup", "Robot",
            "front_camera", "Robot/panda_hand/wrist",
        )
        for name in prims:
            prim = stage.GetPrimAtPath(f"/World/envs/env_0/{name}")
            if not prim.IsValid() or not prim.IsLoaded():
                raise RuntimeError(f"Scene prim did not load: {name}")

        arm = raw_env.scene["robot"]
        joint_ids, names = arm.find_joints(
            [f"panda_joint{i}" for i in range(1, 8)], preserve_order=True
        )
        initial = arm.data.joint_pos[0, joint_ids].clone()
        target = torch.cat((initial, initial.new_tensor([1.0]))).reshape(1, 8)
        for _ in range(6):
            observations, *_ = env.step(target)

        def rgb(camera: str) -> np.ndarray:
            pixels = observations["policy"][camera][0].detach().cpu().numpy().copy()
            if pixels.shape != (480, 640, 3) or pixels.dtype != np.uint8:
                raise RuntimeError(f"{camera}: unexpected RGB shape or dtype: {pixels.shape} {pixels.dtype}")
            if float(pixels.std()) < 1:
                raise RuntimeError(f"{camera}: almost uniform image")
            return pixels

        cameras = ("front", "wrist")
        before = {camera: rgb(camera) for camera in cameras}
        initial = arm.data.joint_pos[0, joint_ids].clone()
        target[0, 0] = initial[0] + 0.20
        for _ in range(36):
            observations, _, terminated, truncated, _ = env.step(target)
            if bool((terminated | truncated).any()):
                raise RuntimeError("Episode ended before the motion check finished")

        final = arm.data.joint_pos[0, joint_ids]
        travel = float((final[0] - initial[0]).item())
        if not travel >= 0.05:
            raise RuntimeError(f"{names[0]} did not follow its target: measured {travel:.4f} rad")

        output = ROOT / "smoke-output" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        output.mkdir(parents=True)
        results = {
            "task": TASK,
            "device": str(raw_env.device),
            "gpu": torch.cuda.get_device_name(0),
            "scene_prims": list(prims),
            "cup_positions_m": {
                name: raw_env.scene[name].data.root_pos_w[0].tolist() for name in ("blue_cup", "pink_cup")
            },
            "joint": names[0],
            "commanded_delta_rad": 0.20,
            "measured_delta_rad": travel,
            "camera_frames": {},
        }
        for camera in cameras:
            after = rgb(camera)
            Image.fromarray(before[camera]).save(output / f"{camera}-before.png")
            Image.fromarray(after).save(output / f"{camera}-after.png")
            results["camera_frames"][camera] = {
                "size_rgb": list(after.shape),
                "standard_deviation": float(after.std()),
                "changed_pixel_fraction": float(np.any(before[camera] != after, axis=-1).mean()),
            }
        (output / "result.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"SMOKE PASS: {output}", flush=True)
        print(json.dumps(results, indent=2), flush=True)
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    run()
