"""Capture two camera observations from one simulator reset without stepping physics."""

from hashlib import sha256
import json
from pathlib import Path


CAMERAS = ("front", "wrist")


def install(env, cfg, directory, rounds, seed):
    import numpy as np

    from capture_mixed_replay import ReplayCapture
    from simulator.utils.rollout_log import start_factors

    if env.num_envs != 1 or not env.sim.has_rtx_sensors():
        raise ValueError("Startup render capture requires one environment and RTX cameras.")

    reset = env.reset
    compute_termination = env.termination_manager.compute
    cameras = {name: env.scene[name] for name in CAMERAS}
    previous_images = {}
    episode = 0

    def capture_terminal_images():
        done = compute_termination()
        if bool(done[0]):
            for name, camera in cameras.items():
                previous_images[name] = camera.data.output["rgb"][0, ..., :3].cpu().contiguous().numpy().copy()
        return done

    def refresh_cameras():
        # Match the two render calls Isaac Lab can perform inside reset.
        env.sim.render()
        env.sim.render()
        for camera in cameras.values():
            camera.reset()
        observation = env.observation_manager.compute(update_history=False)
        return observation, ReplayCapture._copy_policy_observation(observation["policy"])

    def capture_reset(*args, **kwargs):
        nonlocal episode
        if episode >= rounds:
            raise RuntimeError("Unexpected additional reset during startup capture.")
        observation, extra = reset(*args, **kwargs)
        natural = ReplayCapture._copy_policy_observation(observation["policy"])
        scene = start_factors(env.scene, cfg, [0])[0]
        step = env.episode_length_buf.clone()
        _, refreshed = refresh_cameras()
        repeated_observation, repeated = refresh_cameras()
        if (set(natural) != {*CAMERAS, "joint_pos"} or set(refreshed) != set(natural) or set(repeated) != set(natural)
                or natural["joint_pos"].shape != (9,)
                or not np.array_equal(natural["joint_pos"], refreshed["joint_pos"])
                or not np.array_equal(natural["joint_pos"], repeated["joint_pos"])
                or bool((env.episode_length_buf != step).any())
                or start_factors(env.scene, cfg, [0])[0] != scene):
            raise RuntimeError("The reset pair changed physical state or observation contract.")

        episode += 1
        case = f"startup-{episode:02}"
        arrays = {"joint_pos": natural["joint_pos"]}
        for name in CAMERAS:
            for label, images in (("natural", natural), ("refreshed", refreshed), ("repeat", repeated),
                                  ("previous", previous_images)):
                if name in images:
                    frame = images[name]
                    if frame.dtype != np.uint8 or frame.shape != natural[name].shape:
                        raise ValueError(f"Unexpected RGB contract for {case} {label} {name}.")
                    arrays[f"{label}_{name}"] = frame
        np.savez(directory / f"{case}.npz", **arrays)
        metadata = {"scenario": case, "seed": seed, "factors": scene, "instruction": cfg.task_text(env, 0),
                    "original_rerenders_on_reset": cfg.num_rerenders_on_reset, "render_passes_per_refresh": 2,
                    "array_sha256": {name: sha256(frame.tobytes()).hexdigest() for name, frame in arrays.items()}}
        (directory / f"{case}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"[startup capture] wrote {case}", flush=True)
        # This probe feeds the refreshed view. Stock rollouts never install these hooks.
        return repeated_observation, extra

    env.reset = capture_reset
    env.termination_manager.compute = capture_terminal_images


def summarize(directory, seed, rounds):
    import numpy as np

    expected = {f"startup-{index:02}" for index in range(1, rounds + 1)}
    for extension in ("json", "npz"):
        if {path.stem for path in directory.glob(f"*.{extension}")} != expected:
            raise ValueError("Incomplete or duplicated startup cases.")
    cases = []
    for case in sorted(expected):
        meta = json.loads((directory / f"{case}.json").read_text(encoding="utf-8"))
        if (meta["scenario"] != case or meta["seed"] != seed or meta["render_passes_per_refresh"] != 2
                or meta["original_rerenders_on_reset"] != 0):
            raise ValueError(f"Inconsistent reset protocol for {case}.")
        with np.load(directory / f"{case}.npz", allow_pickle=False) as data:
            required = {"joint_pos", *(f"{label}_{cam}" for label in ("natural", "refreshed", "repeat") for cam in CAMERAS)}
            if case != "startup-01":
                required.update(f"previous_{cam}" for cam in CAMERAS)
            if (set(data.files) != required or set(meta["array_sha256"]) != required
                    or any(sha256(data[key].tobytes()).hexdigest() != value
                           for key, value in meta["array_sha256"].items())):
                raise ValueError(f"Missing or modified observations for {case}.")
            row = {"scenario": case, "factors": meta["factors"], "instruction": meta["instruction"],
                   "mae": {}, "equals_previous_terminal": {}}
            for camera in CAMERAS:
                images = {label: data[f"{label}_{camera}"].astype(np.float32)
                          for label in ("natural", "refreshed", "repeat", "previous") if f"{label}_{camera}" in data}
                pairs = (("natural", "refreshed"), ("refreshed", "repeat"),
                         ("natural", "previous"), ("refreshed", "previous"))
                row["mae"][camera] = {f"{left}_vs_{right}": float(np.abs(images[left] - images[right]).mean())
                                      for left, right in pairs if left in images and right in images}
                if "previous" in images:
                    row["equals_previous_terminal"][camera] = bool(np.array_equal(images["natural"], images["previous"]))
        cases.append(row)

    medians = {camera: {comparison: float(np.median([row["mae"][camera][comparison] for row in cases
                                                     if comparison in row["mae"][camera]]))
                        for comparison in cases[-1]["mae"][camera]}
               for camera in CAMERAS}
    return {"seed": seed, "rounds": rounds, "row_unit": "mean absolute channel difference on scale 0–255",
            "median_by_camera": medians,
            "identical_to_previous_terminal_by_camera": {camera: sum(row["equals_previous_terminal"].get(camera, False)
                                                                    for row in cases) for camera in CAMERAS},
            "cases_with_previous_terminal": sum(bool(row["equals_previous_terminal"]) for row in cases),
            "cases": cases}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, choices=range(1, 17), required=True)
    args = parser.parse_args()
    report = summarize(args.directory, args.seed, args.rounds)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["median_by_camera"])
    print(report["identical_to_previous_terminal_by_camera"], "out of", report["cases_with_previous_terminal"])
