"""Choose the next joint-coverage batch from verified collection shards."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from audit_eval_reset_coverage import weights
from fill_eval_grid import CUPS, LIGHT, POSITIONS, cells_for, starts_from_dataset
from fill_joint_grid import cup_distance, joint_cell, prepare
from fill_relative_grid import candidate_profiles


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "datasets/local/cup-stacking-v18-recovery-targeted-blue-light"
PLAN = ROOT / "coverage/v18-relative-light-fill-plan.csv"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def state():
    work = prepare(PLAN, ROOT, 1, 135)
    exemplars = defaultdict(list)
    for profile in work["profiles"]:
        exemplars[profile["priority"]].append(profile)
    completed = defaultdict(list)
    attempted = defaultdict(list)
    batches = []
    previous_paths = set()
    for manifest in sorted((ROOT / "outputs").glob("joint-fill-*/batch.json")):
        batch = read(manifest)
        attempts = Path(batch["attempts"])
        if attempts in previous_paths:
            raise ValueError(f"Duplicate batch manifest for {attempts}.")
        previous_paths.add(attempts)
        audit_path = attempts.with_name("dataset-verification.json")
        records = list(map(json.loads, attempts.read_text(encoding="utf-8-sig").splitlines()))[1:]
        if audit_path.is_file():
            audit = read(audit_path)
            if audit["accepted"] != sum(row["accepted"] for row in records):
                raise ValueError(f"Verification and log disagree for {attempts}.")
            if audit["accepted"]:
                batches.append(batch)
            for row in audit["episodes"]:
                target = row["profile"]["priority"]
                if joint_cell(row["start"]) != joint_cell(exemplars[target][0]):
                    raise ValueError(f"Verified start differs from the original target for {target}.")
                completed[target].append(row["start"])
        elif any(row["accepted"] for row in records):
            raise ValueError(f"Accepted examples must be verified before continuing: {attempts}")
        for row in records:
            source = batch["collector"]
            target = row["profile"]["priority"]
            attempted[target, source].append(row)
    return work["reserved"], exemplars, completed, attempted, batches


def verified_machine_starts(reserved):
    """Reuse proven reset coordinates for a fresh collection under another light."""
    starts = defaultdict(dict)
    for audit_path in sorted((ROOT / "outputs/eval-collection-probe").glob("*/dataset-verification.json")):
        audit = read(audit_path)
        attempts = audit_path.with_name("attempts.jsonl")
        records = {row["attempt"]: row for row in map(json.loads, attempts.read_text(encoding="utf-8-sig").splitlines())
                   if row.get("accepted")}
        for episode in audit["episodes"]:
            pose = records[episode["attempt"]]["start"]
            saved = episode["start"]
            relative = joint_cell(saved)[0]
            if (relative is None or joint_cell(pose)[0] != relative
                    or any(cup_distance(pose, held) <= .019 or cup_distance(saved, held) <= .012
                           for held in reserved)):
                continue
            xy = tuple(round(value, 5) for cup in CUPS for value in pose[POSITIONS][cup][:2])
            starts[relative].setdefault(xy, (pose, audit_path.parent.name, episode["attempt"]))
    return starts


def retry_profile(target, pose, variant, **extra):
    profile = {**target, POSITIONS: pose[POSITIONS], "variant": variant, **extra}
    profile["target_cells"] = {**cells_for(profile), "relative": joint_cell(profile)[0]}
    return profile


def pending_batch(collector, limit, only_first, inventory=None):
    inventory = state() if inventory is None else inventory
    reserved, exemplars, completed, attempted, _ = inventory
    machine = collector == "course_state_machine"
    if machine and not only_first:
        backlog = pending_batch("rgb_teacher", limit, False, inventory)
        if len({profile["priority"] for profile in backlog["profiles"]}) >= 8:
            return {"profiles": [], "reserved": reserved}
    donors = verified_machine_starts(reserved) if machine else {}
    profiles = []
    for priority, options in exemplars.items():
        if only_first and priority > 11:
            break
        target = options[0]
        needed = target["quota"] - len(completed[priority])
        if needed <= 0:
            continue
        history = attempted[priority, collector]
        relative, _ = joint_cell(target)
        if machine:
            if len(history) >= 3:
                continue
            prior_starts = sorted(donors.get(relative, {}).values(),
                                  key=lambda donor: cup_distance(donor[0], target))
            known = [retry_profile(target, pose, f"verified-reset-{index}", source_trial=source,
                                   source_attempt=attempt)
                     for index, (pose, source, attempt) in enumerate(prior_starts, 1)]
            # Prioritize candidate A for previously unseen cells and diversify further retries.
            options = known if len(history) >= 2 else [options[0], *known, *options[1:]]
            attempts_left = 1 if len(history) >= 2 else 2 - len(history)
        if collector == "rgb_teacher":
            if len(attempted[priority, "course_state_machine"]) < 2 or len(history) >= 5:
                continue
            if history:
                phase = history[-1].get("last_phase")
                feedback = "seat" if phase in ("lower", "seat", "release", "retreat", "hold") else "pick_and_seat"
                options = [{**option, "collection_feedback": feedback} for option in options]
            for index, (_, candidate) in enumerate(candidate_profiles(relative), 1):
                options.append(retry_profile(options[0], candidate, f"retry-{index}"))
            attempts_left = needed
        scheduled = []
        for profile in options:
            if (any(cup_distance(profile, row["profile"]) < .001 for row in history)
                    or any(cup_distance(profile, saved) < .015 for saved in completed[priority])
                    or any(cup_distance(profile, held) <= .012 for held in reserved)
                    or any(cup_distance(profile, other) < .015 for other in scheduled)):
                continue
            scheduled.append({**profile, "quota": needed})
            if len(scheduled) == attempts_left:
                break
        if profiles and len(profiles) + len(scheduled) > limit:
            break
        profiles.extend(scheduled)
    return {"profiles": profiles, "reserved": reserved}


def report():
    _, exemplars, completed, attempts, batches = state()
    counts = Counter(map(joint_cell, starts_from_dataset(BASE)))
    _, probabilities = weights()
    quota_remaining = {}
    for priority, options in exemplars.items():
        target = options[0]
        n = len(completed[priority])
        counts[joint_cell(target)] += n
        if n < target["quota"]:
            quota_remaining[priority] = target["quota"] - n
    return {
        "verified_new_episodes": sum(map(len, completed.values())),
        "targets_with_demo": sum(bool(completed[p]) for p in exemplars),
        "covered_of_256": sum(n > 0 for n in counts.values()),
        "eval_probability_with_demo": sum(p for cell, p in probabilities.items() if counts[cell] > 0),
        "priority_11_verified_episodes": sum(len(completed[p]) for p in range(1, 12)),
        "remaining_quotas": quota_remaining,
        "verified_shards": batches,
        "attempts_by_collector": dict(Counter(source for (_, source), rows in attempts.items() for _ in rows)),
        "verified_episodes_by_collector": dict(Counter(
            source for (_, source), rows in attempts.items() for row in rows if row["accepted"]
        )),
        "verified_feedback_episodes": sum(
            bool(row["profile"].get("collection_feedback"))
            for rows in attempts.values() for row in rows if row["accepted"]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["report", "course_state_machine", "rgb_teacher"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--only-first", action="store_true")
    args = parser.parse_args()
    result = report() if args.action == "report" else pending_batch(args.action, args.limit, args.only_first)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.action == "report":
        print(f"{result['covered_of_256']}/256 cells, {result['verified_new_episodes']} new verified episodes.")
    else:
        print(f"{len(result['profiles'])} candidates.")
