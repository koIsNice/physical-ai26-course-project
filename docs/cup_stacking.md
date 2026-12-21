# Cup Stacking experiments

This fork uses the course release at `60e3e6e`. The public task and rollout
script are unchanged. A Windows recording fix retries transient directory
rename failures in the simulator's episode buffer. Dataset and model
locations are listed in Section 7 of the report. Use clean local downloads
outside the checkout or the ignored directories below. All commands start
at the repository root unless noted.

## Recreate the figures without a GPU

Use Python 3.11. Only the plotting scripts require Matplotlib.

```sh
python analysis/verify_results.py
python sd411_widened_eval/tools/make_figs.py
python sd411_widened_eval/tools/fig_v23.py
```

See `sd411_widened_eval/lab_results/figs/`. The last command generates
`f10_v23_same_seed.png` and `f11_keyboard_subset.png`. SD411's 74 CSVs
contain 66 run IDs. The analysis counts each run once.

| W3, evaluation seed 3003 | Reference | v23 |
|---|---:|---:|
| v21 vs v23 | 188/450 | 328/450 |
| v22 vs v23 | 315/450 | 328/450 |
| v22 vs v23, pink Y above 6.582 m | 44/123 | 66/123 |

Each comparison pools the same 150 starts across training seeds 42, 43 and
66. These are repeated starts, not 450 unique layouts. The high-Y subset
was selected after reviewing results and uses a 2 mm boundary tolerance.
The extra 24 demonstrations improved the observed high-Y result. The overall
v22 to v23 change was inconclusive (pooled exact McNemar p = 0.23).

## Train the final ACT

Follow the [course setup](../README.md) for the general environment with
LeRobot 0.4.4 and PyAV. Place the complete v23 directory under `datasets/`
without changing its name or frame order. The two commands below validate
the mask and then launch a fresh single-GPU training run.

```sh
python training/run.py v23 datasets/cup-stacking-v23-control10-keyboard-755 --check
python training/run.py v23 datasets/cup-stacking-v23-control10-keyboard-755 --out outputs/v23
```

The check covers file presence, metadata and mask identity. It does not
decode every frame. The recipe uses seed 42, batch 8, 200,000 updates,
four workers, ResNet-18 initialized with ImageNet weights and AdamW with
learning rate 1e-5 for both backbone and policy. The checkpoint saves
every 20,000 steps. The training configuration predicts 100 actions and
defaults to executing 25 at inference. The reported evaluation overrides
that default to 50. Exact retraining results can vary by hardware and seed.

The sampler excludes 53,705 of 688,090 training starts, leaving 634,385.
It reads the mask and accompanying index report under `meta/` and leaves
the underlying trajectories intact. The shared launcher clears inherited
experimental PAI_* flags and activates the mask for v23 only. Stock
LeRobot training does not automatically apply this mask.

For unmasked baselines, use `python training/run.py act DATASET_DIR` or
`python training/run.py diffusion DATASET_DIR`. These default to 20,000
steps. The Diffusion preset uses two observations, a horizon of 16,
eight executed actions and ten DDIM inference steps. The [VLA pilots](../training/VLA/)
are separate from the submission policy.

## Evaluate an existing checkpoint

Use the course **simulation** environment with cameras, GPU and assets
installed. Place the downloaded final policy directory, including both
processors, directly at `checkpoints/v23`, or pass the path to a trained
`pretrained_model` directory. Use `--check` to print the command without
starting Isaac Sim.

```sh
python evaluation/rollout.py checkpoints/v23 --condition public
python evaluation/rollout.py checkpoints/v23 --condition w2
python evaluation/rollout.py checkpoints/v23 --condition w3
```

The launcher passes 150 episodes, two environments and action horizon
50 to `scripts/rollout.py`. Default seeds are 2030 for public, 3002 for
W1/W2 and 3003 for W3. Logs go to `outputs/rollout/`. W1–W3 are team
stress tests. The private evaluation distribution is unknown.

## Verify the public coverage grids

```sh
python scripts/store.py ingest --dataset datasets/cup-stacking-v23-control10-keyboard-755
python scripts/store.py verify --store stores/cup-stacking-v23-control10-keyboard-755 --spec analysis/public_grid/object_pose.ttl analysis/public_grid/image_augmentation.ttl
```

Each cup and the light cover 16/16 cells separately. The verifier ignores
samples outside each grid, including deliberate outer-ring starts. These
are marginal distributions. See [collection notes](../data_collection/README.md)
for the teacher, recovery protocol, keyboard commands and dataset assembly.
