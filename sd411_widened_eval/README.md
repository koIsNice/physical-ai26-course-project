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

## Key results (v21 vs v23, same training seed, same start poses)

Reproduced by `python tools/fig_v23.py` (writes `lab_results/figs/figs_data_v23.md`).

| Range | Training seeds | v21 | v23 | v23 wins : losses | Exact McNemar p |
|---|---|---:|---:|---|---|
| Public ±10 cm (eval seed 2030) | 42/43/66 | 448/450 | 450/450 | 2 : 0 | 0.5 |
| W1 ±12 cm (3002) | 42/43 | 284/300 | 296/300 | 15 : 3 | 0.0075 |
| W2 ±15 cm (3002) | 42/43/66 | 393/450 | 420/450 | 37 : 10 | 9.8e-05 |
| W3 ±20 cm (fresh eval seed 3003) | 42/43/66 | 188/450 | 328/450 | 153 : 13 | 1.7e-31 |

The v23 acceptance test (no loss on public, not worse on W2, significant gain on W3 with a fresh eval seed)
was fixed before v23 was trained. The 24 keyboard-assisted demonstrations (v22 → v23) raise W3 success
for the pink cup beyond the public box at high Y from 44/123 to 66/123 (25 : 3, p = 2.7e-05); this subset
was chosen after the results, but it is the region the demonstrations were recorded for.

## Run index

`RUNS.md` lists every run (model, range, eval seed, success) and is rebuilt by `python tools/run_index.py`
(standard library only). Runs with the same eval seed and range can be paired episode by episode.

## Credits

Evaluation protocol, widened-range configs, the evaluation runs in this folder and their analysis:
[Sd96411](https://github.com/Sd96411) (SD411), Group 2. Integration into the course fork: [koIsNice](https://github.com/koIsNice).
