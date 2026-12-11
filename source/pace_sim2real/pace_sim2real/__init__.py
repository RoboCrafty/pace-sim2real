# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

"""
PACE: Precise Adaptation through Continuous Evolution

Public Python API for the pace_sim2real package.
"""

# Optimizer (simulator independent)
from .optim import CMAESOptimizer

__all__ = ["CMAESOptimizer"]

# Isaac Lab task configs. Optional so that the MuJoCo workflow works without Isaac Lab installed.
try:
    from .tasks.manager_based.pace.pace_sim2real_env_cfg import (
        PaceSim2realEnvCfg,
        PaceSim2realSceneCfg,
        PaceCfg,
    )

    __all__ += ["PaceSim2realEnvCfg", "PaceSim2realSceneCfg", "PaceCfg"]
except ImportError:  # isaaclab not installed
    pass
