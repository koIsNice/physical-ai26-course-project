"""Plan new training and disjoint tests for far-blue Cup Stacking starts."""
import argparse
import json
from math import dist

import numpy as np

from compare_v6_grasps import URDF, franka_kinematics
from fill_eval_grid import BOUNDS, CUPS, CELLS, cell_point, cells_for, starts_from_dataset
from fill_joint_grid import cup_distance, joint_cell
from pathlib import Path
from verify_v7_students import fixed_cases, read_log


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets/local/cup-stacking-v18-joint256-verified"


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + chr(10), encoding="utf-8")
    temporary.replace(path)


REPORT = ROOT / "outputs/far-blue-335"
DEST = ROOT / "datasets/local/cup-stacking-v19-far-blue-359"
BANDS = ((.28,.30),(.30,.32),(.32,.34))
PLAN = REPORT / "plan.json"
ARCHIVE = ROOT / "outputs/goal-act-hansliao-org-v18m-80k-b045c25a-80000-steps"
TARGET = 24


def create():
    rng = np.random.default_rng(46577)
    arm = np.array([[0.,-np.pi/4,0.,-3*np.pi/4,0.,np.pi/2,np.pi/4]])
    tcp = franka_kinematics(ROOT/URDF)(arm)[1][0,:2].tolist()
    original = starts_from_dataset(DATASET)
    base_reserve = [row["factors"] for row in fixed_cases().values()]
    base_reserve.extend(row["factors"] for seed in (77241,62431)
                        for row in read_log(ARCHIVE/f"public-{seed}-rollouts.jsonl")[1:])
    def choose(band, lighting, avoid, separation):
        lo,hi = band
        for _ in range(150000):
            xy = {cup:rng.uniform(*np.asarray(BOUNDS[cup]).T) for cup in CUPS}
            xy["blue_cup"][1] = rng.uniform(6.50 if lo < .32 else 6.55, 6.575)
            radius = dist(xy["blue_cup"],tcp)
            if not lo+.003 <= radius < hi-.003 or dist(*xy.values()) < .119:
                continue
            # Keep the reset and its settling drift inside each absolute/relative grid cell.
            if any(min(a-l,h-a)<.005 for cup in CUPS for a,(l,h) in zip(xy[cup],BOUNDS[cup],strict=True)):
                continue
            profile={"object_position":{cup:np.round(xy[cup],5).tolist() for cup in CUPS},
                     "lighting":{"rect_light":list(cell_point("rect_light",lighting))}}
            if any(cup_distance(profile, held)<=separation for held in avoid):
                continue
            delta=xy["pink_cup"]-xy["blue_cup"]
            if any(abs(x-round(x/.1)*.1)<.006 for x in delta):
                continue
            profile["target_cells"]={**cells_for(profile),"relative":joint_cell(profile)[0]}
            return profile
        raise RuntimeError(f"No usable candidate for {band} {lighting}")
    test=[]
    for i,j in enumerate([0,0,0,1,1,1,2,2]):
        factors=choose(BANDS[j],CELLS[(3*i+1)%16],base_reserve+original+[r["factors"] for r in test],.022)
        # Use full object xyz for the evaluation's exact reset cross-check.
        factors["object_position"]={cup:[*xy,1.] for cup,xy in factors["object_position"].items()}
        factors.pop("target_cells")
        test.append({"case":f"far-blue-{i+1:02}","factors":factors,
                     "instruction":"pick up the blue cup and place it on the pink cup."})
    reserved=base_reserve+[r["factors"] for r in test]
    profiles=[]
    used=[]
    for i in range(TARGET):
        band=BANDS[i%3]
        light=CELLS[(5*i)%16]
        options=[]
        for k in range(4):
            p=choose(band,light,reserved+used,.019)
            used.append(p)
            p.update(priority=i+1,variant="ABCD"[k],quota=1,stage="full_stack",target_case="",
                     blue_tcp_range_m=list(band),reset_tcp_xy_m=tcp)
            options.append(p)
        profiles.append(options)
    write_json(PLAN,{"reserved":reserved,"groups":profiles,"tcp_xy_m":tcp,"bands_m":BANDS})
    write_json(REPORT/"heldout-far-cases.json",test)
    print("Planned", len(profiles),"targets with",len(used),"candidate starts and",len(test),"held-out starts",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","machine"))
    args=parser.parse_args()
    REPORT.mkdir(parents=True,exist_ok=True)
    if args.action=="plan":
        create()
    else:
        p=json.loads(PLAN.read_text())
        write_json(REPORT/"machine.json",{"reserved":p["reserved"],"profiles":[g[0] for g in p["groups"]]})


if __name__=="__main__":
    main()
