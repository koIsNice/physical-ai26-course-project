"""Course Cup Stacking configuration with one reserved reset pinned for evaluation."""

import os
from pathlib import Path
import sys

import gymnasium as gym
from isaaclab.utils import configclass
from simulator.tasks.external import resolve_task
from simulator.utils.domain_randomization import randomize_light, reset_objects_apart

from fill_eval_grid import apply_profile
from fill_v6_quotas import benchmark_starts


COURSE_EVAL = Path(__file__).resolve().parent / "../eval/cup_stacking_eval.py"
course_id = resolve_task(str(COURSE_EVAL))
module_name, config_name = gym.spec(course_id).kwargs["env_cfg_entry_point"].split(":")
CourseConfig = getattr(sys.modules[module_name], config_name)
START_NAME = os.environ["PAI_V7_FIXED_START"]
STARTS = benchmark_starts()


@configclass
class FixedCupV7Config(CourseConfig):
    def __post_init__(self):
        super().__post_init__()
        apply_profile(list(vars(self.events).values()), self, STARTS[START_NAME],
                      reset_objects_apart, randomize_light)


TASK_ID = "V7-FixedPublicCupStacking-v0"
gym.register(id=TASK_ID, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}:FixedCupV7Config"})
