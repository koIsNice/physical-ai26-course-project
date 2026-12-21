"""Audit SD411 records and reproduce the W3 comparisons using only Python."""
import csv
from pathlib import Path
from math import comb

ROOT = Path(__file__).resolve().parents[1] / "sd411_widened_eval/lab_results/csv_wide"
FIELDS = "item_id score blue_x blue_y pink_x pink_y light temp".split()
PAIRS = (("T181", "T197", "T1903"), ("T188", "T205", "T185"), ("T187", "T194", "T1952"))


def read_runs():
    runs = {}
    for path in sorted(ROOT.glob("*.csv")):
        run = path.stem.split("_")[0]
        with path.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != FIELDS:
                raise ValueError(path)
            rows = list(reader)
        values = {int(r["item_id"]): tuple(float(r[k]) for k in FIELDS[1:]) for r in rows}
        if (len(rows) != 150 or len(values) != 150 or any(v[0] not in (0, 1) for v in values.values())
                or runs.setdefault(run, values) != values):
            raise ValueError(path)
    return runs


def compare(runs, index, high_y=False):
    left = right = wins = losses = n = 0
    for triple in PAIRS:
        a, b = runs[triple[index]], runs[triple[2]]
        if a.keys() != b.keys():
            raise ValueError(triple)
        for item, x in a.items():
            y = b[item]
            if x[1:] != y[1:]:
                raise ValueError((triple, item))
            if high_y and x[4] <= 6.582:
                continue
            n += 1
            left += int(x[0])
            right += int(y[0])
            wins += y[0] > x[0]
            losses += y[0] < x[0]
    d = wins + losses
    p = min(1, 2 * sum(comb(d, j) for j in range(min(wins, losses)+1)) / 2**d)
    print(f"v{21+index} vs v23, high-Y only={high_y}: {left}/{n} vs {right}/{n}, "
          f"v23 wins/losses={wins}/{losses}, pooled McNemar p={p:.3g}")


if __name__ == "__main__":
    runs = read_runs()
    print(len(runs), "distinct run IDs")
    compare(runs, 0)
    compare(runs, 1)
    compare(runs, 1, high_y=True)
