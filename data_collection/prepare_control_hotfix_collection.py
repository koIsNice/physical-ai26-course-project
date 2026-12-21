"""Prepare replacement targets from persisted starts and prioritize coverage gaps."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from fill_eval_grid import CUPS, LIGHT, POSITIONS, cells_for
from fill_joint_grid import cup_distance, joint_cell

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "outputs/control-settings-hotfix"
EARLY = ROOT / "datasets/local/cup-stacking-v19-far-blue-359"
JOINT = ROOT / "outputs/joint-coverage-campaign-20261208-162120/assembly.json"
FAR = ROOT / "outputs/far-blue-335/plan.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def create_plan():
    impact = read(REPORT / "collection-impact.json")
    keyboard = {int(index) for index in impact["keyboard_index_zero_based"]}
    machine = set(range(79)) - keyboard
    start = 189
    for batch in read(JOINT)["verified_shards"]:
        count = read(Path(batch["dataset"]) / "meta/info.json")["total_episodes"]
        if batch["collector"] == "course_state_machine":
            machine.update(range(start, start + count))
        start += count
    assert start == 335 and len(machine) == 169
    far = read(FAR)
    reserved = far["reserved"]
    tcp = far["tcp_xy_m"]
    columns = ["episode_index", *(f"{POSITIONS}.{cup}" for cup in CUPS), f"{LIGHT}.rect_light"]
    rows = pq.read_table(EARLY / "data", columns=columns, filters=[("frame_index", "=", 0)]).sort_by(
        "episode_index").to_pylist()
    targets = []
    for row in rows:
        idx = row["episode_index"]
        if idx in machine:
            continue
        profile = dict(old_episode=idx, priority=idx+1, quota=1, variant="original", stage="full_stack",
            source="keyboard" if idx in keyboard else "far_blue" if idx >= 335 else "custom_teacher",
            object_position={cup: row[f"{POSITIONS}.{cup}"][:2] for cup in CUPS},
            lighting={"rect_light": row[f"{LIGHT}.rect_light"]})
        profile["target_cells"] = dict(cells_for(profile), relative=joint_cell(profile)[0])
        profile["heldout_separation_m"] = round(min(cup_distance(profile, held) for held in reserved), 7)
        if idx >= 335:
            from math import dist
            radius = dist(profile[POSITIONS]["blue_cup"], tcp)
            profile["blue_tcp_range_m"] = next(band for band in far["bands_m"] if band[0] <= radius < band[1])
            profile["reset_tcp_xy_m"] = tcp
        targets.append(profile)
    assert len(targets) == 190 and sum(t["old_episode"] < 335 for t in targets) == 166
    return reserved, targets


def pilot():
    reserved, targets = create_plan()
    plans = {p["old_episode"]: p for p in targets}
    gaps = read(REPORT/"collection-impact.json")["versions"]["cup-stacking-v18-joint256-verified"]["lost_without_keyboard"]
    priority = {i for gap in gaps for i in gap["keyboard_episode_indices"]}
    pilots = []
    for idx in (sorted(priority) + sorted(p["old_episode"] for p in targets
                if p["source"] == "keyboard" and p["old_episode"] not in priority) + [335, 343, 358]):
        p = plans[idx]
        if p["heldout_separation_m"] > .012 and all(p["target_cells"].values()):
            pilots.append(p)
    assert priority.issubset({p["old_episode"] for p in pilots}), pilots
    write(REPORT/"replacement-targets.json", dict(reserved=reserved, profiles=targets))
    write(REPORT/"pilot.json", dict(reserved=reserved, profiles=pilots))
    write(REPORT/"pilot-profiles.json", pilots)
    print(f"{len(targets)} replacement targets; {len(pilots)} initial attempts")


if __name__ == "__main__":
    pilot()
