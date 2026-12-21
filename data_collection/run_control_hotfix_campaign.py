"""Run the verified replacement campaign without relabeling old trajectories."""

from collections import Counter, defaultdict
import ctypes
import json
from datetime import datetime
from math import dist
from pathlib import Path
import random
import subprocess
import sys
from time import sleep

from fill_eval_grid import CUPS, POSITIONS, cell_point, cells_for
from fill_joint_grid import cup_distance, joint_cell
from prepare_control_hotfix_collection import REPORT, ROOT, read, write

BATCH_SIZE = 18


def recipe(legacy):
    kind, mode = legacy["kind"], legacy["mode"]
    if kind == "placement_recovery":
        return "low-placement" if mode.get("low_placement") else "placement"
    if kind == "grasp_recovery":
        return "grasp-waypoints" if mode.get("grasp_recovery_waypoints") else "grasp"
    return "standard"


def schedule_profile(target, legacy, reserved, history):
    profile = dict(legacy.get("profile", {}), **target)
    old = target["old_episode"]
    runs = len(history)
    goals = cells_for(target)
    relative = joint_cell(target)
    rng = random.Random(1201401 + old * 10009 + runs)
    original = legacy.get("profile", {})
    prior_xy = {tuple(tuple(row["profile"][POSITIONS][cup]) for cup in CUPS) for row in history}

    def valid(candidate):
        xy = candidate[POSITIONS]
        if cells_for(candidate) != goals or joint_cell(candidate) != relative:
            return False
        if tuple(tuple(xy[cup]) for cup in CUPS) in prior_xy:
            return False
        if dist(*xy.values()) < .114 or min(cup_distance(candidate, x) for x in reserved) < .017:
            return False
        if "blue_tcp_range_m" in target:
            low, high = target["blue_tcp_range_m"]
            if not low+.002 <= dist(xy["blue_cup"], target["reset_tcp_xy_m"]) < high-.002:
                return False
        return True

    # The first retry can reuse the original reset command, if it still
    # targets the same observed cell and was not tested in this campaign.
    exact = dict(profile, **{POSITIONS: original.get(POSITIONS, profile[POSITIONS])})
    if runs <= 1 and valid(exact):
        profile = exact
    else:
        for _ in range(12000):
            xy = {}
            for cup in CUPS:
                corners = [cell_point(cup, goals[cup], (f, f)) for f in (.144, .856)]
                xy[cup] = [round(rng.uniform(a,b), 7) for a,b in zip(*corners, strict=True)]
            candidate = dict(profile, **{POSITIONS:xy})
            if valid(candidate):
                profile = candidate
                break
        else:
            raise ValueError(f"No disjoint in-cell reset for target {old} with {runs} attempts")
    profile["variant"] = f"hotfix-{runs+1}"
    if runs >= 10 and profile.get("near_rim_recovery"):
        gaps = (.115, .119, .112, .117, .120, .114)
        profile["collection_measured_recovery_gap_m"] = gaps[(runs - 10) % len(gaps)]
    if history and recipe(legacy)=="standard" and runs>=2 and not profile.get("collection_feedback"):
        phase=history[-1]["last_phase"]
        profile["collection_feedback"]="seat" if phase in {"lower","seat","release","retreat","hold"} else "pick_and_seat"
        if runs >= 4:
            profile["collection_feedback"]="pick_and_seat"
    return profile


def collected(targets):
    accepted, attempts = {}, defaultdict(list)
    for status in sorted(REPORT.glob("*-status.json")):
        audit = read(status)
        if audit["phase"] != "verified":
            continue
        logs = Path(audit["attempts"])
        if audit["course_commit"]!="60e3e6ec4c347115e1da25fcbc75410c79f1bafd":
            raise ValueError(f"Wrong course revision in {logs}")
        header, *rows = [json.loads(s) for s in logs.read_text(encoding="utf-8-sig").splitlines()]
        assert header["reset_rerenders"] == 5
        assert len(rows)==audit["attempted"] and all(row["physx_joint_damping"]==[10.0]*9 for row in rows)
        by_attempt = {}
        for row in rows:
            idx = row["profile"]["old_episode"]
            attempts[idx].append(row)
            by_attempt[row["attempt"]] = row
        if not audit["accepted"]:
            continue
        verification=read(logs.with_name("dataset-verification.json"))
        assert len(verification["episodes"])==audit["accepted"]==sum(row["accepted"] for row in rows)
        for demo in verification["episodes"]:
            idx=demo["profile"]["old_episode"]
            target=targets[idx]
            if (cells_for(demo["start"]) != cells_for(target) or joint_cell(demo["start"]) != joint_cell(target)):
                continue
            row = by_attempt[demo["attempt"]]
            if "blue_tcp_range_m" in target:
                low, high = target["blue_tcp_range_m"]
                radius = dist(demo["start"][POSITIONS]["blue_cup"][:2], target["reset_tcp_xy_m"])
                if not low <= radius < high:
                    continue
            correction = row.get("recovery") or row.get("grasp_recovery")
            witness = None
            if correction is not None:
                offset, aligned = (correction[event]["step"]-6 for event in ("offset", "realigned"))
                if not 0 <= offset < aligned < demo["frames"]:
                    raise ValueError(f"Invalid recorded correction witness for target {idx}")
                witness = dict(offset_frame=offset, realigned_frame=aligned)
            accepted.setdefault(idx,dict(dataset=audit["source"],episode=demo["episode"],frames=demo["frames"],
                start=demo["start"],audit=str(logs.with_name("dataset-verification.json")),
                recovery=bool(row.get("recovery")),grasp_recovery=bool(row.get("grasp_recovery")),witness=witness))
    return accepted, attempts


def main():
    manifest=read(REPORT/"replacement-targets.json")
    targets={p["old_episode"]:p for p in manifest["profiles"]}
    legacy={int(i):p for i,p in read(REPORT/"legacy-teacher-provenance.json").items()}
    legacy.update({i:dict(kind="keyboard",profile={},mode={}) for i,p in targets.items() if p["source"]=="keyboard"})
    assert set(legacy)==set(targets)
    reserved=manifest["reserved"]
    while not (REPORT/"pilot-status.json").is_file():
        pid=read(REPORT/"pilot-process.json")["pid"]
        kernel32=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel32.OpenProcess.restype=ctypes.c_void_p
        handle=kernel32.OpenProcess(0x00100000,False,pid)
        if not handle:
            raise RuntimeError(f"Pilot process {pid} exited before writing its verification status")
        try:
            if kernel32.WaitForSingleObject(ctypes.c_void_p(handle),0)==0:
                raise RuntimeError(f"Pilot process {pid} exited without verification")
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
        sleep(10)
    if read(REPORT/"pilot-status.json")["phase"]!="verified":
        raise RuntimeError("Pilot must pass persisted control/data verification before the campaign")
    sequence=1
    while True:
        accepted, attempts=collected(targets)
        todo=sorted(set(targets)-set(accepted))
        summary=dict(time=datetime.now().astimezone().isoformat(),verified=len(accepted),required=len(targets),
            remaining=todo,verified_by_kind=dict(Counter(legacy[i]["kind"] for i in accepted)),
            replacements=accepted)
        write(REPORT/"campaign-progress.json",summary)
        if not todo:
            print("All replacement episodes verified. Assembling versioned datasets.",flush=True)
            subprocess.run([sys.executable,"-u","assemble_control_hotfix_datasets.py"],cwd=ROOT,check=True)
            return
        eligible=[i for i in todo if len(attempts[i]) < (
            16 if legacy[i]["profile"].get("near_rim_recovery") else 10
        )]
        if not eligible:
            raise RuntimeError(f"Repeated failures require a revised collection strategy: {todo}")
        # First restore the original keyboard coverage, then give all
        # remaining recipes one attempt before scheduling expensive retries.
        eligible.sort(key=lambda i:(i not in range(79),len(attempts[i]),i))
        selected=recipe(legacy[eligible[0]])
        group=[i for i in eligible if recipe(legacy[i])==selected][:BATCH_SIZE]
        profiles=[schedule_profile(targets[i],legacy[i],reserved,attempts[i]) for i in group]
        while (REPORT/f"batch-{sequence:03}-status.json").exists():
            sequence+=1
        batch=f"batch-{sequence:03}"
        write(REPORT/f"{batch}.json",dict(reserved=reserved,profiles=profiles,recipe=selected))
        write(REPORT/f"{batch}-profiles.json",profiles)
        print(f"{batch} {selected}: {len(profiles)} attempts, {len(accepted)}/{len(targets)} verified",flush=True)
        command=["pwsh","-NoProfile","-File","run-control-hotfix-collection.ps1","-Batch",batch]
        with (REPORT/f"{batch}.runner.log").open("w",encoding="utf-8") as output:
            subprocess.run(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=True)
        sequence+=1


if __name__=="__main__":
    main()
