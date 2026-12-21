# Historical VLA experiments

These appendix pilots used the original 335-episode collection (252,008
frames) before the control fix. The 335-episode Control 10 release is a
different dataset. These are reference scripts, not part of final training.
They require local pretrained inputs, CUDA BF16 and the original pilot
data at `datasets/local/cup-stacking-v18-joint256-verified` under the fork.

- SmolVLA uses local `base/` and `vlm/` directories under `smolvla-joint335/`.
  Set PAI_SMOLVLA_BATCH to 4 and PAI_SMOLVLA_REPORT to a writable run
  directory named smolvla-joint335-batch4. Run train.py for 4k updates.
  For resume_20k.py, set PAI_SMOLVLA_STEPS to 20000 or 30000 and use
  sibling report folders ending in -20k and -30k respectively.
- X-VLA expects `xvla-joint335/base/`. Run `train.py --batch 4` there for
  4k updates. Use `xvla-joint335-20k/train.py` for continuation. The
  `--unfreeze-vision` variant starts from the same 4k checkpoint.

The pilots did not use the final ACT training budget or a fully paired
set of starts. Their scores are not a controlled architecture ranking.
