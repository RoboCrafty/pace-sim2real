# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

"""
Utility functions and actuator models for PACE.
"""

from .paths import project_root

__all__ = ["project_root"]

# Isaac Lab actuator models. Optional so that the MuJoCo workflow works without Isaac Lab installed.
try:
    from .pace_actuator_cfg import PaceDCMotorCfg
    from .pace_actuator import PaceDCMotor

    __all__ += ["PaceDCMotorCfg", "PaceDCMotor"]
except ImportError:  # isaaclab not installed
    pass
