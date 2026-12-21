"""報告／簡報／海報共用圖表：全部數字取自 4070 results.tsv 與 lab_results/csv_wide 的逐回合 CSV。
用法：uv run --with matplotlib python tools/make_figs.py  → lab_results/figs/*.png ＋ figs_data.md（表格版）
v21 結果出來後，在 VERSIONS／SEEDS_W1 等清單加一列再重跑。
"""

import csv
import sys

if __name__ == "__main__" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WIDE = ROOT / "lab_results/csv_wide"
OUT = ROOT / "lab_results/figs"
sys.path.insert(0, str(ROOT / "tools"))
from wide_breakdown import POS  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)
TABLE = []


def wilson(s, n, z=1.96):
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def title(ax, t, sub):
    ax.set_title(t, loc="left", fontsize=13, color=TEXT, pad=22, fontweight="bold")
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9.5, color=TEXT2)


def hbar(ax, rows, color_of):
    for i, (lab, s, n) in enumerate(rows):
        lo, hi = wilson(s, n)
        p = 100 * s / n
        ax.barh(i, p, height=0.55, color=color_of(lab), edgecolor="white", linewidth=2)
        ax.plot([lo, hi], [i, i], color=TEXT, lw=1.2)
        ax.text(hi + 1, i, f"{p:.1f}%  ({s}/{n})", va="center", fontsize=10, color=TEXT)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def fig_versions():
    rows = [
        ("v18m, 100k", 112, 150),
        ("v18c10m, 100k", 128, 150),
        ("v19c10m, 100k", 131, 150),
        ("v19c10m, 200k", 143, 150),
        ("v20m (+near/retry demos), 200k", 148, 150),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    hbar(ax, rows, lambda lab: BLUE if lab.startswith("v20") else GRAY)
    ax.set_xlim(0, 118)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Success rate (%), 95% Wilson CI")
    title(ax, "Data iterations raised public-range success", "Course eval @60e3e6e, seed 2026, 150 episodes each, action horizon 50")
    fig.savefig(OUT / "f1_versions.png")
    TABLE.append(("f1_versions（seed 2026）", rows))


def excess_cm(r):
    return max(max(lo - float(r[k]), float(r[k]) - hi, 0) for k, (lo, hi) in POS.items()) * 100


BINS = [("in range", 0, 0.2), ("0-1", 0.2, 1), ("1-2", 1, 2), ("2-3", 2, 3), ("3-5", 3, 5), (">5", 5, 99)]


def binned(files):
    acc = {b[0]: [0, 0] for b in BINS}
    for f in files:
        for r in csv.DictReader(open(WIDE / f)):
            e = excess_cm(r)
            for lab, lo, hi in BINS:
                if lo <= e < hi or (lab == "in range" and e < 0.2):
                    acc[lab][0] += int(float(r["score"]) >= 1)
                    acc[lab][1] += 1
                    break
    return [(lab, *acc[lab]) for lab, _, _ in BINS]


V21_3001 = ["T141_v21m-s42-200k_Ww1_S3001_h50.csv", "T142_v21m-s42-200k_Ww2_S3001_h50.csv", "T143_v21m-s42-200k_Ww3_S3001_h50.csv"]


def fig_distance(with_v21=False):
    series = [("v20 (200k)", ["R101.csv", "R103.csv", "R105.csv"], BLUE), ("v19 (200k)", ["R102.csv", "R104.csv", "R106.csv"], ORANGE)]
    if with_v21:
        series = [("v21 (200k)", V21_3001, AQUA)] + series
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, (name, files, col) in enumerate(series):
        rows = binned(files)
        xs = [i + (k - (len(series) - 1) / 2) * 0.12 for i in range(len(rows))]
        ps = [100 * s / n for _, s, n in rows]
        ax.plot(xs, ps, color=col, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
        for x, (_, s, n) in zip(xs, rows):
            lo, hi = wilson(s, n)
            ax.plot([x, x], [lo, hi], color=col, lw=1, alpha=0.6)
        TABLE.append((f"{'f8' if with_v21 else 'f2'}_distance {name}", rows))
    n = [r[2] for r in binned(series[0][1])]
    ax.set_xticks(range(len(BINS)), [f"{b[0]}\n(n={m})" for b, m in zip(BINS, n)])
    ax.set_xlabel("How far the farthest cup starts outside the public range (cm)")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-3, 105)
    ax.legend(frameon=False, loc="upper right")
    if with_v21:
        title(ax, "v21 holds up as far as the ring data reaches, not beyond", "W1-W3 pooled, seed 3001 (also used to pick the ring data), 450 paired episodes per model; bars = 95% CI")
        fig.savefig(OUT / "f8_distance_v21.png")
    else:
        title(ax, "Success falls off as cups start outside the public range", "W1-W3 pooled, seed 3001, 450 paired episodes per model; bars = 95% CI")
        fig.savefig(OUT / "f2_distance.png")


def fig_scatter():
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    cen = {"blue": (8.90, 6.48), "pink": (9.10, 6.48)}
    pts = {True: ([], []), False: ([], [])}
    for f in ["R101.csv", "R103.csv", "R105.csv"]:
        for r in csv.DictReader(open(WIDE / f)):
            best = max(("blue", "pink"), key=lambda c: max(abs(float(r[f"{c}_x"]) - cen[c][0]), abs(float(r[f"{c}_y"]) - cen[c][1])))
            dx = (float(r[f"{best}_x"]) - cen[best][0]) * 100
            dy = (float(r[f"{best}_y"]) - cen[best][1]) * 100
            ok = float(r["score"]) >= 1
            pts[ok][0].append(dx)
            pts[ok][1].append(dy)
    ax.scatter(*pts[True], s=26, c=BLUE, edgecolors="white", linewidths=0.8, label=f"success ({len(pts[True][0])})")
    ax.scatter(*pts[False], s=30, c=ORANGE, marker="x", linewidths=1.6, label=f"failure ({len(pts[False][0])})")
    ax.plot([-10, 10, 10, -10, -10], [-10, -10, 10, 10, -10], color=TEXT, lw=1.2, ls="--")
    ax.text(0, -0.6, "public range ±10 cm", fontsize=9.5, color=TEXT, ha="center", va="top", bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    ax.set_xlabel("x offset of the outermost cup (cm)")
    ax.set_ylabel("y offset (cm)  (+y = farther from robot)")
    ax.set_aspect("equal")
    ax.set_xlim(-21, 21)
    ax.set_ylim(-21, 21)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False, fontsize=9.5)
    title(ax, "v20 failures sit outside the public box", "W1-W3, seed 3001, 450 episodes; one point per episode")
    fig.savefig(OUT / "f3_scatter_v20.png")
    TABLE.append(("f3_scatter v20 success/failure", [("success", len(pts[True][0]), 450), ("failure", len(pts[False][0]), 450)]))


def fig_factor():
    rows = [
        ("Public ranges (3 seeds pooled)", 446, 450),
        ("Lighting widened only (W2l)", 147, 150),
        ("Position widened only, ±15 cm (W2p)", 71, 150),
        ("Both widened (W2)", 67, 150),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    hbar(ax, rows, lambda lab: BLUE)
    ax.set_xlim(0, 118)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("v20-200k success rate (%), 95% Wilson CI")
    title(ax, "Position, not lighting, drives the drop", "Lighting 1500-10000 / 2500-7500 K; W2 vs W2p use identical start poses (paired p=0.42)")
    fig.savefig(OUT / "f4_factor.png")
    TABLE.append(("f4_factor v20-200k", rows))


def fig_seeds():
    rows = [("v20 seed 42 (4070)", 129, 150), ("v20 seed 43", 139, 150), ("v20 seed 66", 118, 150), ("v20 seed 67", 131, 150), ("v20 seed 42, batch 32, 100k", 124, 150), ("v19c10m-200k (baseline)", 103, 150)]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    hbar(ax, rows, lambda lab: ORANGE if lab.startswith("v19") else BLUE)
    ax.set_xlim(0, 118)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Success rate on W1 (%), 95% Wilson CI")
    title(ax, "Every v20 seed beats v19 on the widened eval", "W1: ±12 cm, lighting 2000-9000; seed 3001, 150 paired episodes; all five v20 vs v19 p<0.01")
    fig.savefig(OUT / "f5_seeds_w1.png")
    TABLE.append(("f5_seeds W1 seed 3001", rows))


def fig_steps():
    v19 = [(60, 79), (80, 73), (100, 131), (120, 122), (140, 141), (160, 140), (180, 141), (200, 143)]
    v20 = [(100, 143), (200, 149)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name, pts, col, dy in [("v19c10m (eval seed 2026)", v19, GRAY, -16), ("v20 (eval seed 2029)", v20, BLUE, 8)]:
        xs = [p[0] for p in pts]
        ys = [100 * p[1] / 150 for p in pts]
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
        TABLE.append((f"f6_steps {name}", [(f"{x}k", s, 150) for x, s in pts]))
    ax.set_xlabel("Training steps (k), batch 8")
    ax.set_ylabel("Success rate (%)")
    ax.set_xticks([60, 80, 100, 120, 140, 160, 180, 200])
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    title(ax, "Training to 200k steps pays off", "150 episodes per point; v20 100k vs 200k paired +4.0 pp [+1.3, +7.3]")
    fig.savefig(OUT / "f6_steps.png")


def fig_v21():
    conds = [("Public ranges (seed 2030)", 149, 149, "+0.0 pp [-1.9, +1.9]"),
             ("W1 ±12 cm (seed 3002)", 129, 140, "+7.3 pp, p=0.027"),
             ("W2 ±15 cm (seed 3002)", 70, 128, "+38.7 pp, p<1e-14")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (lab, v20, v21, note) in enumerate(conds):
        for j, (s, col, nm) in enumerate([(v20, BLUE, "v20 (443 eps)"), (v21, AQUA, "v21 (+128 ring eps)")]):
            y = i + (j - 0.5) * 0.36
            lo, hi = wilson(s, 150)
            ax.barh(y, 100 * s / 150, height=0.32, color=col, edgecolor="white", linewidth=2, label=nm if i == 0 else None)
            ax.plot([lo, hi], [y, y], color=TEXT, lw=1.2)
            ax.text(hi + 1, y, f"{100 * s / 150:.1f}%  ({s}/150)", va="center", fontsize=9.5, color=TEXT)
        TABLE.append((f"f7_v21 {lab}", [("v20 s42-200k", v20, 150), ("v21 s42-200k", v21, 150)]))
    ax.set_yticks(range(len(conds)), [f"{c[0]}\n{c[3]}" for c in conds])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 118)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Success rate (%), 95% Wilson CI; same start poses per row")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2, fontsize=9.5)
    title(ax, "Ring data fixes the widened range, costs nothing inside", "Seed 42, 200k, batch 8; fresh eval seeds not used when choosing the ring data; paired difference under each label")
    fig.savefig(OUT / "f7_v21.png")


# (condition, training seed, v21 run ID, v20 run ID): same eval seed → same start poses
SAME_SEED = [
    ("Public (2030)", 42, "T123", "T124"),
    ("Public (2030)", 43, "T164", "T133"),
    ("W1 ±12 cm (3002)", 42, "T121", "T122"),
    ("W1 ±12 cm (3002)", 67, "T151", "T152"),
    ("W1 ±12 cm (3002)", 43, "T161", "T132"),
    ("W1 ±12 cm (3002)", 66, "T173", "T171"),
    ("W2 ±15 cm (3002)", 42, "T125", "T126"),
    ("W2 ±15 cm (3002)", 67, "T153", "T154"),
    ("W2 ±15 cm (3002)", 43, "T162", "T163"),
    ("W2 ±15 cm (3002)", 66, "T174", "T172"),
]


def scores(run_id):
    f = sorted(WIDE.glob(f"{run_id}_*.csv"))
    return [int(float(r["score"])) for r in csv.DictReader(open(f[0]))] if f else None


def mcnemar(w, l):
    from math import comb

    n = w + l
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(w, l) + 1)) / 2**n) if n else 1.0


def same_seed_rows():
    rows = []
    for cond, seed, a, b in SAME_SEED:
        x, y = scores(a), scores(b)
        if x is None or y is None:
            continue
        d = [p - q for p, q in zip(x, y)]
        n, m = len(d), sum(d) / len(d)
        h = 1.96 * sqrt(sum((v - m) ** 2 for v in d) / (n - 1) / n)
        w, l = d.count(1), d.count(-1)
        rows.append((cond, seed, sum(x), sum(y), n, 100 * m, 100 * h, w, l, mcnemar(w, l)))
    return rows


def fig_same_seed():
    rows = same_seed_rows()
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.6))
    labels, prev = [], None
    for i, (cond, seed, s21, s20, n, m, h, w, l, p) in enumerate(rows):
        col = AQUA if p < 0.05 and m > 0 else GRAY
        ax.plot([m - h, m + h], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.plot(m, i, "o", ms=8, color=col, mec="white", mew=2)
        ps = f"p={p:.2g}" if p >= 1e-4 else "p<1e-4"
        ax.text(m + h + 1.5, i, f"{m:+.1f}  ({s21} vs {s20}/{n}, {w}:{l}, {ps})", va="center", fontsize=9, color=TEXT)
        labels.append(f"{cond if cond != prev else ''}  seed {seed}")
        prev = cond
        TABLE.append((f"f9_same_seed {cond} seed {seed}", [(f"v21 s{seed}", s21, n), (f"v20 s{seed}", s20, n)]))
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(range(len(rows)), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-10, 80)
    ax.set_xlabel("v21 − v20 success (pp), paired 95% CI; both models trained with the same seed")
    title(ax, "Same seed, same start poses: the ±15 cm gain holds for every seed", "Green = exact McNemar p<0.05. Labels: successes v21 vs v20, wins:losses, p. W1 gain is small and seed-dependent")
    fig.savefig(OUT / "f9_same_seed.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_versions, fig_distance, fig_scatter, fig_factor, fig_seeds, fig_steps, fig_v21, lambda: fig_distance(True), fig_same_seed):
        f()
    with open(OUT / "figs_data.md", "w", encoding="utf-8") as fh:
        fh.write("# 圖表數字（表格版；全部取自 4070 逐回合結果）\n")
        for name, rows in TABLE:
            fh.write(f"\n## {name}\n\n| 項目 | 成功 | 回合 | % |\n|---|---:|---:|---:|\n")
            for lab, s, n in rows:
                fh.write(f"| {lab} | {s} | {n} | {100 * s / n:.1f} |\n" if n else f"| {lab} | {s} | {n} | — |\n")
    print("ok", sorted(p.name for p in OUT.iterdir()))
