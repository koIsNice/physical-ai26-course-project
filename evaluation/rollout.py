"""Launch the unchanged course evaluator from the simulation environment."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {"public": 2030, "w1": 3002, "w2": 3002, "w3": 3003,
         "w2p": 3001, "w2l": 3001, "lc": 2030}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--condition", choices=SEEDS, default="public")
    p.add_argument("--seed", type=int)
    p.add_argument("--rounds", type=int, default=150)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    ckpt = args.checkpoint.resolve()
    for name in ("config.json", "model.safetensors"):
        if not (ckpt / name).is_file():
            p.error(f"Missing {name} in checkpoint directory")
    if args.rounds < 1:
        p.error("Specify a positive number of episodes")
    task = ROOT / "eval/cup_stacking_eval.py"
    if args.condition != "public":
        task = ROOT / "sd411_widened_eval/eval_cfg" / f"wide_{args.condition}.py"
    seed = SEEDS[args.condition] if args.seed is None else args.seed
    cmd = [sys.executable, "scripts/rollout.py", "--task", str(task.resolve(strict=True)),
           "--policy_type", "lerobot-act", "--policy_checkpoint_path", str(ckpt),
           "--policy_action_horizon", "50", "--num_envs", "2", "--seed", str(seed),
           "--eval_rounds", str(args.rounds), "--headless", "--enable_cameras"]
    if args.check:
        print(*cmd, sep="\n")
    else:
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
