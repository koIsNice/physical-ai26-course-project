"""放寬範圍評估拆解：每個 CSV 依「位置／光照是否超出公開範圍」分四格；給兩個 CSV 時另算配對差與 exact McNemar。
用法：python3 tools/wide_breakdown.py A.csv [B.csv]   （A、B 須同 EVALF 同 seed，item 對齊）
公開範圍取自 course eval @60e3e6e（csv_1215 實測 min/max 對帳）：
  blue x 8.80–9.00、pink x 9.00–9.20、兩杯 y 6.38–6.58；光強 2500–8000；色溫 3000–6500。
"""

import csv
import sys

if __name__ == "__main__" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from math import comb

EPS = 0.002
POS = {"blue_x": (8.80, 9.00), "pink_x": (9.00, 9.20), "blue_y": (6.38, 6.58), "pink_y": (6.38, 6.58)}
LIGHT = {"light": (2500, 8000), "temp": (3000, 6500)}


def out(row, rng):
    return any(not (lo - EPS <= float(row[k]) <= hi + EPS) for k, (lo, hi) in rng.items())


def ydir(row):
    ys = [float(row["blue_y"]), float(row["pink_y"])]
    hi = any(y > 6.58 + EPS for y in ys)
    lo = any(y < 6.38 - EPS for y in ys)
    xo = out(row, {k: v for k, v in POS.items() if k.endswith("_x")})
    return "y高" if hi else "y低" if lo else "x" if xo else "內"


def load(p):
    return {r["item_id"]: r for r in csv.DictReader(open(p))}


def cells(rows):
    c = {}
    for r in rows.values():
        k = ("位置外" if out(r, POS) else "位置內") + "/" + ("光外" if out(r, LIGHT) else "光內")
        s, n = c.get(k, (0, 0))
        c[k] = (s + int(float(r["score"]) >= 1), n + 1)
    return c


def bydir(rows):
    c = {}
    for r in rows.values():
        k = ydir(r)
        s, n = c.get(k, (0, 0))
        c[k] = (s + int(float(r["score"]) >= 1), n + 1)
    return c


def show(name, rows):
    tot = sum(int(float(r["score"]) >= 1) for r in rows.values())
    print(f"{name}: {tot}/{len(rows)} = {100 * tot / len(rows):.1f}%")
    for k in ["位置內/光內", "位置內/光外", "位置外/光內", "位置外/光外"]:
        s, n = cells(rows).get(k, (0, 0))
        print(f"  {k}: {s}/{n}" + (f" = {100 * s / n:.0f}%" if n else ""))
    print("  位置超出方向（任一杯）:", {k: f"{s}/{n}" for k, (s, n) in sorted(bydir(rows).items())})


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


if __name__ == "__main__":
    a = load(sys.argv[1])
    show(sys.argv[1], a)
    if len(sys.argv) > 2:
        b = load(sys.argv[2])
        show(sys.argv[2], b)
        ids = sorted(set(a) & set(b), key=int)
        mism = [i for i in ids if any(abs(float(a[i][k]) - float(b[i][k])) > 1e-3 for k in POS)]
        print(f"配對 {len(ids)} 回合，起始位置不一致 {len(mism)} 回合")
        wa = sum(1 for i in ids if float(a[i]["score"]) >= 1 > float(b[i]["score"]))
        wb = sum(1 for i in ids if float(b[i]["score"]) >= 1 > float(a[i]["score"]))
        print(f"A 贏 {wa}、B 贏 {wb}；差 {100 * (wa - wb) / len(ids):+.1f}pp；exact McNemar p={mcnemar(wa, wb):.2g}")
