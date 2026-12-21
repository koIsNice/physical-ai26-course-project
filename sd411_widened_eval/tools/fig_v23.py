"""v23 圖（英文，簡報／報告用）。數字全部從 lab_results/csv_wide 逐回合結果算。
用法：uv run -q --with matplotlib python tools/fig_v23.py
  → lab_results/figs/f10_v23_same_seed.png、f11_keyboard_subset.png，並在 figs_data_v23.md 寫表格版
新結果到了：在 CONDS 補 run ID 後重跑（缺檔的 seed 自動略過）。
"""

import csv
import sys

if __name__ == "__main__" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import make_figs as M  # noqa: E402

plt = M.plt
WIDE = M.WIDE
EPS = 0.002

# (label, [(seed, v21 run, v23 run)])
CONDS = [
    ("Public range\n(±10 cm)", [(42, "T123", "T1901"), (43, "T164", "T183"), (66, "T175", "T1950")]),
    ("W1  ±12 cm", [(42, "T121", "T201"), (43, "T161", "T186")]),
    ("W2  ±15 cm", [(42, "T125", "T1902"), (43, "T162", "T184"), (66, "T174", "T1951")]),
    ("W3  ±20 cm\n(fresh eval seed)", [(42, "T181", "T1903"), (43, "T188", "T185"), (66, "T187", "T1952")]),
]
# v22 vs v23, same training seed, W3 seed 3003
KB_PAIRS = [(42, "T197", "T1903"), (43, "T205", "T185"), (66, "T194", "T1952")]


def rows(run_id):
    f = sorted(WIDE.glob(f"{run_id}_*.csv"))
    return list(csv.DictReader(open(f[0]))) if f else None


def mcnemar(w, l):
    n = w + l
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(w, l) + 1)) / 2**n) if n else 1.0


def paired(pairs, sel=lambda r: True):
    """pairs: [(seed, A run, B run)] → (sA, sB, n, B wins, A wins, seeds used)"""
    sa = sb = n = w = l = 0
    used = []
    for seed, a, b in pairs:
        ra, rb = rows(a), rows(b)
        if ra is None or rb is None:
            continue
        assert len(ra) == len(rb) == 150
        used.append(seed)
        for x, y in zip(ra, rb):
            assert x["item_id"] == y["item_id"] and all(abs(float(x[key])-float(y[key])) < 1e-4 for key in ("blue_x", "blue_y", "pink_x", "pink_y", "light", "temp")), (a, b)
            if not sel(x):
                continue
            p, q = int(float(x["score"])), int(float(y["score"]))
            n += 1
            sa += p
            sb += q
            w += q > p
            l += p > q
    return sa, sb, n, w, l, used


def pstr(p):
    return f"p={p:.2g}" if p >= 1e-4 else "p<1e-4"


def fig_v23(md):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    md.append("\n## f10 v23 vs v21（同訓練 seed、同起點）\n\n| 條件 | seeds | v21 | v23 | 回合 | v23贏:輸 | p |\n|---|---|---:|---:|---:|---|---|\n")
    labels = []
    for i, (lab, pairs) in enumerate(CONDS):
        sa, sb, n, w, l, used = paired(pairs)
        p = mcnemar(w, l)
        md.append(f"| {lab.replace(chr(10), ' ')} | {'/'.join(map(str, used))} | {sa} | {sb} | {n} | {w}:{l} | {p:.2g} |\n")
        for j, (s, col, nm) in enumerate([(sa, M.GRAY, "v21 (571 episodes)"), (sb, M.BLUE, "v23 (755 episodes: +outer ring, +keyboard far-Y)")]):
            y = i + (j - 0.5) * 0.36
            lo, hi = M.wilson(s, n)
            ax.barh(y, 100 * s / n, height=0.32, color=col, edgecolor="white", linewidth=2, label=nm if i == 0 else None)
            ax.plot([lo, hi], [y, y], color=M.TEXT, lw=1.2)
            ax.text(hi + 1, y, f"{100 * s / n:.1f}%  ({s}/{n})", va="center", fontsize=10.5, color=M.TEXT, fontweight="bold" if j else "normal")
        ax.text(101, i + 0.45, f"v23 wins {w}, loses {l}, {pstr(p)}", va="center", fontsize=9, color=M.TEXT2)
        labels.append(lab + ("\nseed " if len(used) == 1 else "\nseeds ") + f"{'/'.join(map(str, used))}")
    ax.set_yticks(range(len(CONDS)), labels, fontsize=10.5)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 132)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Success rate (%), line = 95% Wilson CI; each row pairs v21 and v23 trained with the same seed, on the same start poses")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, -0.3), ncol=2, fontsize=10.5)
    M.title(ax, "v23 holds the public range and nearly doubles success at ±20 cm", "150 episodes per model per seed; W3 uses eval seed 3003, never used to choose data")
    fig.savefig(M.OUT / "f10_v23_same_seed.png")


def fig_keyboard(md):
    def pink_far(r):
        return float(r["pink_y"]) > M.POS["pink_y"][1] + EPS

    subs = [("All W3 episodes", lambda r: True), ("Pink cup beyond the\npublic box at high Y\n(what the 24 keyboard\nepisodes target)", pink_far), ("Everything else", lambda r: not pink_far(r))]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    md.append("\n## f11 v22 vs v23（同訓練 seed 42/43/66、W3 3003）\n\n| 子集 | v22 | v23 | 回合 | v23贏:輸 | p |\n|---|---:|---:|---:|---|---|\n")
    for i, (lab, sel) in enumerate(subs):
        sa, sb, n, w, l, used = paired(KB_PAIRS, sel)
        p = mcnemar(w, l)
        md.append(f"| {lab.replace(chr(10), ' ')} | {sa} | {sb} | {n} | {w}:{l} | {p:.2g} |\n")
        for j, (s, col, nm) in enumerate([(sa, M.GRAY, "v22 (v21 + 160 outer-ring episodes)"), (sb, M.BLUE, "v23 (v22 + 24 keyboard far-Y episodes)")]):
            y = i + (j - 0.5) * 0.36
            lo, hi = M.wilson(s, n)
            ax.barh(y, 100 * s / n, height=0.32, color=col, edgecolor="white", linewidth=2, label=nm if i == 0 else None)
            ax.plot([lo, hi], [y, y], color=M.TEXT, lw=1.2)
            ax.text(hi + 1, y, f"{100 * s / n:.0f}%  ({s}/{n})", va="center", fontsize=10.5, color=M.TEXT, fontweight="bold" if j else "normal")
        ax.text(101, i + 0.45, f"v23 wins {w}, loses {l}, {pstr(p)}", va="center", fontsize=9, color=M.TEXT2)
    ax.set_yticks(range(len(subs)), [s[0] for s in subs], fontsize=10)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 132)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Success rate (%), W3 ±20 cm, seed 3003; training seeds 42, 43 and 66 pooled, same start poses")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, -0.36), ncol=1, fontsize=10)
    M.title(ax, "24 keyboard demonstrations improve far-Y success", "Subset chosen after the fact, but it is the region the keyboard data was recorded for")
    fig.savefig(M.OUT / "f11_keyboard_subset.png")


if __name__ == "__main__":
    M.OUT.mkdir(parents=True, exist_ok=True)
    md = ["# v23 圖表數字（表格版；全部取自 4070 逐回合結果）\n"]
    fig_v23(md)
    fig_keyboard(md)
    (M.OUT / "figs_data_v23.md").write_text("".join(md), encoding="utf-8")
    print("Wrote", M.OUT / "figs_data_v23.md")
