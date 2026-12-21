"""Use the course evaluator with the same LeRobot installation used for training."""

from functools import partial
import importlib.util
import os
from pathlib import Path
import sys
import traceback

CAPTURE_STRIDE = 10  # The 60 Hz Cup Stacking evaluator yields 6 captured frames per simulated second.
CAPTURE_SIZE = (240, 180)


def main():
    import h5py  # Load h5py's HDF5 DLLs before Kit loads its own on Windows.

    script = Path(sys.argv.pop(1)).resolve()
    capture_dir = None
    vision_args = None
    if sys.argv[1:2] == ["--capture-dir"]:
        capture_dir = Path(sys.argv[2])
        del sys.argv[1:3]
    elif sys.argv[1:2] == ["--vision-cup"]:
        vision_args = Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
        del sys.argv[1:5]
    sys.argv[0] = str(script)
    spec = importlib.util.spec_from_file_location("course_rollout", script)
    rollout = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rollout
    spec.loader.exec_module(rollout)

    # The course worker strips fields for older LeRobot versions. Here both
    # processes use 0.4.4, and Diffusion needs its trained image resize setting.
    rollout._patch_lerobot_config = lambda checkpoint: None
    standard_policy_class = rollout.get_policy_class

    class SeededSyncPolicy(rollout.LeRobotSyncPolicy):
        def __init__(self, policy_type, pretrained_name_or_path, camera_infos,
                     actions_per_chunk, device, debug_policy_shapes=False):
            marker = Path(pretrained_name_or_path) / "concept_act.json"
            if marker.is_file():
                if policy_type != "act":
                    raise ValueError("The ConceptACT checkpoint requires the ACT rollout interface")
                from concept_act_policy import ConceptACTPolicy

                rollout.get_policy_class = lambda name: ConceptACTPolicy if name == "act" else standard_policy_class(name)
            try:
                super().__init__(policy_type, pretrained_name_or_path, camera_infos,
                                 actions_per_chunk, device, debug_policy_shapes)
            finally:
                rollout.get_policy_class = standard_policy_class
            camera_keys = [key.removeprefix("observation.images.") for key in self.policy.config.image_features]
            missing = set(camera_keys) - camera_infos.keys()
            if missing:
                raise ValueError(f"Missing cameras required by checkpoint: {sorted(missing)}")
            self.camera_keys = camera_keys
            self.lerobot_features = self._build_lerobot_features({key: camera_infos[key] for key in camera_keys})
            print(f"[SyncPolicy] Checkpoint cameras: {self.camera_keys}", flush=True)
            if self.policy.config.type == "diffusion":
                # The simulator also samples reset poses on CUDA. Give policy noise
                # its own generator so it cannot change the next reset's cup poses.
                generator = rollout.torch.Generator(device=self.device)
                generator.manual_seed(rollout.args_cli.seed)
                self.diffusion_generator = generator
                model = self.policy.diffusion
                model.conditional_sample = partial(model.conditional_sample, generator=generator)
            if self.policy.config.type == "smolvla":
                # Keep flow-matching noise separate from CUDA scene resets.
                generator = rollout.torch.Generator(device=self.device)
                generator.manual_seed(rollout.args_cli.seed)

                def sample_noise(shape, device):
                    return rollout.torch.randn(shape, device=device, dtype=rollout.torch.float32,
                                               generator=generator)

                self.policy.model.sample_noise = sample_noise

    rollout.LeRobotSyncPolicy = SeededSyncPolicy
    phase_settings = os.environ.get("PAI_PHASED_ACT_SETTINGS")
    if phase_settings:
        from phased_act_policy import make_phased_policy

        rollout.LeRobotSyncPolicy = make_phased_policy(
            SeededSyncPolicy, phase_settings, os.environ["PAI_PHASED_ACT_SWITCH_LOG"], rollout.torch,
            completion_weights=os.environ.get("PAI_PHASED_ACT_COMPLETION_WEIGHTS")
        )
    handoff_output = os.environ.get("PAI_V7_HANDOFF_DIR")
    if handoff_output:
        from benchmark_v7_handoff import run

        run(rollout, Path(handoff_output), act_comparison=os.environ.get("PAI_V7_HANDOFF_ACT_COMPARISON") == "1",
            seated=os.environ.get("PAI_V7_HANDOFF_SEATED") == "1",
            pregrasp=os.environ.get("PAI_V7_HANDOFF_PREGRASP") == "1",
            repeats=int(os.environ.get("PAI_V7_HANDOFF_REPEATS", "1")),
            comparison_label=os.environ.get("PAI_V7_HANDOFF_ACT_VARIANT", "weighted"))
        return
    vision_output = os.environ.get("PAI_CUP_VISION_EVAL_DIR")
    if vision_args or vision_output:
        from benchmark_vision_cup import run

        if vision_args is None:
            vision_args = (Path(vision_output), Path(os.environ["PAI_CUP_VISION_LOCATOR"]),
                           int(os.environ.get("PAI_CUP_VISION_RANDOM_ROUNDS", "0")))
        run(rollout, *vision_args, capture_frames=os.environ.get("PAI_CUP_VISION_CAPTURE_FRAMES") == "1")
        return
    benchmark_dir = os.environ.get("PAI_MIXED_BENCHMARK_DIR")
    if benchmark_dir:
        from benchmark_mixed import run_benchmark

        model_only = os.environ.get("PAI_MIXED_BENCHMARK_MODEL")
        if not model_only and os.environ.get("PAI_MIXED_BENCHMARK_ACT_ONLY") == "1":
            model_only = "act"
        capture_stride = int(os.environ.get("PAI_MIXED_BENCHMARK_REPLAY_STRIDE", "0"))
        capture_start_step = int(os.environ.get("PAI_MIXED_BENCHMARK_REPLAY_START_STEP", "1"))
        replay_repeats = int(os.environ.get("PAI_MIXED_BENCHMARK_REPLAY_REPEATS", "1"))
        public_source = os.environ.get("PAI_MIXED_BENCHMARK_PUBLIC_SOURCE")
        custom_plan = os.environ.get("PAI_MIXED_BENCHMARK_CUSTOM_PLAN")
        if capture_stride < 0:
            raise ValueError("Replay capture stride must be positive.")
        if capture_start_step < 1:
            raise ValueError("Replay capture start step must be positive.")
        if replay_repeats < 1:
            raise ValueError("Replay repeats must be positive.")
        run_benchmark(rollout, Path(benchmark_dir), int(os.environ.get("PAI_MIXED_BENCHMARK_STEPS", "1000")),
                      replay_scenario=os.environ.get("PAI_MIXED_BENCHMARK_REPLAY"),
                      run_tag=os.environ.get("PAI_MIXED_BENCHMARK_RUN_TAG"),
                      model_only=model_only, replay_capture_stride=capture_stride or None,
                      replay_start_step=capture_start_step, replay_repeats=replay_repeats,
                      replay_trace_only=os.environ.get("PAI_MIXED_BENCHMARK_TRACE_ONLY") == "1",
                      capture_all=os.environ.get("PAI_MIXED_BENCHMARK_CAPTURE_ALL") == "1",
                      public_source=Path(public_source) if public_source else None,
                      custom_plan=Path(custom_plan) if custom_plan else None)
        return
    audit_dir = os.environ.get("PAI_GRASP_AUDIT_DIR")
    if audit_dir:
        from audit_grasp import run_audit

        run_audit(rollout, Path(audit_dir))
        return
    if capture_dir is not None:
        from PIL import Image

        if rollout.args_cli.num_envs != 1:
            raise ValueError("Rollout frame capture requires a single environment.")
        capture_dir.mkdir(parents=True, exist_ok=False)

        class RecordingSyncPolicy(SeededSyncPolicy):
            episode = 0

            def reset(self):
                super().reset()
                self.episode += 1
                self.step = 0
                self.episode_dir = capture_dir / f"{self.episode:02}"
                self.episode_dir.mkdir()

            def _build_raw_observation(self, observation_dict, env_index):
                raw = super()._build_raw_observation(observation_dict, env_index)
                if self.step % CAPTURE_STRIDE == 0:
                    width, height = CAPTURE_SIZE
                    frame = Image.new("RGB", (width * 2, height))
                    for index, camera in enumerate(("front", "wrist")):
                        image = Image.fromarray(raw[camera]).resize(CAPTURE_SIZE, Image.Resampling.BILINEAR)
                        frame.paste(image, (index * width, 0))
                    frame.save(self.episode_dir / f"{self.step:05}.png", compress_level=1)
                self.step += 1
                return raw

        rollout.LeRobotSyncPolicy = RecordingSyncPolicy
    rollout.main()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        os._exit(1)
