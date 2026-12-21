"""Local training presets. Run from the course fork root. No upload or evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
MASK_SHA256 = "766da097b120746344b732b89e6860bee049f9c7c64f800bdfe43790298942c4"


def check_v23(root, info):
    path = root / "meta/grasp-detour-mask.npy"
    if hashlib.sha256(path.read_bytes()).hexdigest() != MASK_SHA256:
        raise ValueError("Expected the published v23 exclusion mask")
    mask = np.load(path, allow_pickle=False)
    report = json.loads(path.with_name("grasp-training-indices.json").read_text(encoding="utf8"))
    if (info["total_episodes"], info["total_frames"], info["fps"]) != (755, 688090, 60):
        raise ValueError("Unexpected v23 metadata")
    if (mask.shape != (688090,) or mask.dtype != np.bool_ or
            int(mask.sum()) != report["excluded_anchors"] or
            int((~mask).sum()) != report["training_anchors"] or
            root.name != Path(report["dataset"]).name):
        raise ValueError("Keep the original v23 directory name and matching mask metadata")
    print(f"v23: {mask.sum()} excluded, {(~mask).sum()} eligible starts", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=["v23", "act", "diffusion"])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--check", action="store_true", help="Check inputs without starting training")
    args = parser.parse_args()
    root = args.dataset.resolve(strict=True)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf8"))
    for folder, ext in [("data", "*.parquet"), ("videos", "*.mp4")]:
        if not any((root / folder).rglob(ext)):
            parser.error(f"Missing {folder} files")
    final = args.recipe == "v23"
    steps = args.steps if args.steps is not None else (200000 if final else 20000)
    if steps < 1:
        parser.error("Steps must be positive")
    out = (args.out or Path("outputs") / args.recipe).resolve()
    env = {k: v for k, v in os.environ.items() if not k.startswith("PAI_")}
    if final:
        env["PAI_GRASP_DETOUR_MASK"] = str(check_v23(root, info))
    policy = "diffusion" if args.recipe == "diffusion" else "act"
    opts = [
        f"--dataset.root={root}", f"--dataset.repo_id=local/{root.name}", "--dataset.video_backend=pyav",
        f"--policy.type={policy}", "--policy.device=cuda", "--policy.push_to_hub=false",
        "--wandb.enable=false", "--seed=42", "--batch_size=8", "--num_workers=2" if policy == "diffusion" else "--num_workers=4",
        f"--steps={steps}", f"--save_freq={min(20000, steps)}", "--log_freq=200",
        "--eval_freq=20000" if final else "--eval_freq=0", f"--output_dir={out}",
    ]
    if policy == "act":
        opts.extend(["--policy.chunk_size=100", "--policy.n_action_steps=25",
                     "--policy.optimizer_lr=1e-5", "--policy.optimizer_lr_backbone=1e-5"])
    else:
        opts.extend(["--policy.n_obs_steps=2", "--policy.horizon=16", "--policy.n_action_steps=8",
                     "--policy.down_dims=[256,512,1024]", "--policy.noise_scheduler_type=DDIM",
                     "--policy.num_inference_steps=10", "--policy.scheduler_warmup_steps=100"])
    if args.check:
        print(*opts, sep="\n")
        return
    if out.exists():
        parser.error("Choose a new output directory")
    subprocess.run([sys.executable, str(HERE / "train_policy.py"), *opts], check=True, env=env)


if __name__ == "__main__":
    main()
