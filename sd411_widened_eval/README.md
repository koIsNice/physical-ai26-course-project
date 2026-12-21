# Widened-range stress evaluations (SD411)

Our own stress tests for start poses outside the public evaluation range, used in Sections 4.1–4.2 of the report.
They are not the course's private test; the private range is unknown.

## Evaluation configs (`eval_cfg/`)
Each file is the course evaluation file `eval/cup_stacking_eval.py` (course repo commit 60e3e6e) with only the
start-pose and lighting ranges changed:

| File | Cup offset from range centre | Light intensity | Colour temp (K) |
|---|---|---|---|
| (public, course file) | ±10 cm | 2500–8000 | 3000–6500 |
| `wide_w1.py` | ±12 cm | 2000–9000 | 2750–7000 |
| `wide_w2.py` | ±15 cm | 1500–10000 | 2500–7500 |
| `wide_w3.py` | ±20 cm | 1000–12000 | 2000–8000 |
| `wide_w2p.py` | ±15 cm | public | public |
| `wide_w2l.py` | public | 1500–10000 | 2500–7500 |
| `wide_lc.py` | public | public (light colour variation 0.4) | public |

Run exactly like the public evaluation, replacing the task file:

    python scripts/rollout.py --task=<path>/wide_w3.py <same arguments as the public evaluation>

Use the same evaluation seed and verify the recorded starts before pairing results.

## Per-episode results (`lab_results/csv_wide/`)
One CSV per evaluation run (150 episodes): `item_id, score, blue_x, blue_y, pink_x, pink_y, light, temp`.
File names: `<run id>_<model>_<range>_S<eval seed>_h50.csv` (h50 = 50 actions executed per inference).

## Analysis (`tools/`)
- `wide_breakdown.py A.csv [B.csv]`: success inside/outside the public range and by direction; with two files,
  a paired comparison (exact McNemar).
- `make_figs.py`, `fig_v23.py`: regenerate the report figures into `lab_results/figs/`
  (`uv run --with matplotlib python tools/fig_v23.py`).

## Rebuild from this directory

    python tools/make_figs.py
    python tools/fig_v23.py

The 74 files represent 66 distinct run IDs. R101 through R108 have short
aliases used by the plotting scripts. Do not count these runs twice.
The v23 charts are f10 and f11. Older overview plots also use summary
values in make_figs.py. The CSV files contain scores and initial conditions,
not demonstration frames. SD411 provided the configs, results and analysis.
The submission adds portable output handling and checks the item IDs, four
coordinates and both light parameters in the v23 comparisons.
