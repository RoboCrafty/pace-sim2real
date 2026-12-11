# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

"""Record a chirp excitation of the joints and save it for ``fit.py``.

Two modes:

* real robot (default): edit :class:`RobotInterface` below for your hardware (3 small methods), then run
      python scripts/pace/data_collection.py --robot_name my_robot --joints j1 j2 ... --rate 400
* synthetic data from a MuJoCo model with known "ground truth" actuator parameters (pipeline test):
      python scripts/pace/data_collection.py --robot_name my_robot --sim_xml path/to/robot.xml

Output: ``data/<robot_name>/chirp_data.pt`` with
    ``time`` (T,), ``dof_pos`` (T, J) measured positions, ``des_dof_pos`` (T, J) commanded positions.

Safety: start with a small ``--amplitude``, keep the robot supported (fixed base) and the e-stop in reach.
"""

import argparse
import time

import numpy as np
import torch

from pace_sim2real.utils import project_root


class RobotInterface:
    """Hardware interface. EDIT THIS CLASS for every robot (CAN, serial, ROS, vendor SDK, ...).

    Joint order must match ``--joints``; positions are in radians.
    """

    def __init__(self, joint_names):
        self.joint_names = joint_names
        # TODO: connect to the robot / motor drivers here

    def start(self):
        """Enable the motors and switch them to position control (optional)."""

    def read_joint_positions(self) -> np.ndarray:
        """Return the measured joint positions, shape (num_joints,)."""
        raise NotImplementedError("Implement RobotInterface.read_joint_positions for your hardware.")

    def send_joint_targets(self, target_pos: np.ndarray) -> None:
        """Send position targets, shape (num_joints,). The robot's PD gains must match fit.py's kp/kv."""
        raise NotImplementedError("Implement RobotInterface.send_joint_targets for your hardware.")

    def stop(self):
        """Disable the motors / return to a safe state (optional)."""


def chirp_trajectory(center, amplitude, duration, rate, min_frequency, max_frequency):
    """Linear chirp around ``center`` (num_joints,), returns time (T,) and targets (T, num_joints)."""
    num_steps = int(duration * rate)
    t = np.linspace(0.0, duration, num_steps, endpoint=False)
    f0, f1 = min_frequency, max_frequency
    # Linear chirp: phase = 2*pi*(f0*t + (f1-f0)/(2*duration)*t^2)
    phase = 2 * np.pi * (f0 * t + ((f1 - f0) / (2 * duration)) * t**2)
    return t, center[None, :] + amplitude * np.sin(phase)[:, None]


def record_real(robot, targets, rate):
    """Play the targets at ``rate`` Hz and record the measured positions (read before each command)."""
    dof_pos = np.zeros_like(targets)
    robot.start()
    try:
        t_start = time.perf_counter()
        for k in range(targets.shape[0]):
            while time.perf_counter() < t_start + k / rate:
                pass  # busy-wait for accurate timing
            dof_pos[k] = robot.read_joint_positions()
            robot.send_joint_targets(targets[k])
            if k % int(rate) == 0:
                print(f"[INFO]: {k / rate:.1f} / {targets.shape[0] / rate:.1f} s")
    finally:
        robot.stop()
    return dof_pos


def record_sim(args, joint_order, center, duration):
    """Synthetic recording: MuJoCo model with known actuator parameters (used to test the pipeline)."""
    from pace_sim2real.mujoco_backend import MujocoPaceSim

    sim = MujocoPaceSim(args.sim_xml, joint_order, population=1, max_delay_steps=10)
    rate = 1.0 / sim.dt
    t, targets = chirp_trajectory(center, args.amplitude, duration, rate, args.min_frequency, args.max_frequency)
    num_joints = len(joint_order)
    # ground truth: armature, viscous friction, static friction, encoder bias, delay [steps]
    truth = np.concatenate([np.full(num_joints, 0.1), np.full(num_joints, 1.0), np.full(num_joints, 0.05),
                            np.full(num_joints, 0.05), [5.0]])[None, :]
    sim.set_params(truth)
    pos = sim.rollout(center, targets)[0]  # encoder frame, includes bias
    return t, targets, pos - sim.bias[0]  # the real encoder reports the position without bias


def main():
    parser = argparse.ArgumentParser(description="Chirp data collection for PACE.")
    parser.add_argument("--robot_name", type=str, required=True, help="Output folder name in data/.")
    parser.add_argument("--joints", type=str, nargs="+", default=None, help="Joint names (data order).")
    parser.add_argument("--sim_xml", type=str, default=None, help="Generate synthetic data from this MuJoCo XML.")
    parser.add_argument("--rate", type=float, default=400.0, help="Control/recording rate in Hz (real robot).")
    parser.add_argument("--min_frequency", type=float, default=0.1, help="Chirp start frequency in Hz.")
    parser.add_argument("--max_frequency", type=float, default=10.0, help="Chirp end frequency in Hz.")
    parser.add_argument("--duration", type=float, default=20.0, help="Chirp duration in seconds.")
    parser.add_argument("--amplitude", type=float, default=0.3, help="Chirp amplitude in rad (all joints).")
    args = parser.parse_args()

    if args.sim_xml:
        from fit import actuated_joints

        joint_order = args.joints or actuated_joints(args.sim_xml)
        t, targets, dof_pos = record_sim(args, joint_order, np.zeros(len(joint_order)), args.duration)
    else:
        if not args.joints:
            parser.error("--joints is required for a real robot.")
        robot = RobotInterface(args.joints)
        center = np.asarray(robot.read_joint_positions(), dtype=np.float64)  # chirp around the current pose
        t, targets = chirp_trajectory(center, args.amplitude, args.duration, args.rate,
                                      args.min_frequency, args.max_frequency)
        dof_pos = record_real(robot, targets, args.rate)

    data_dir = project_root() / "data" / args.robot_name
    data_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "time": torch.tensor(t, dtype=torch.float32),
        "dof_pos": torch.tensor(dof_pos, dtype=torch.float32),
        "des_dof_pos": torch.tensor(targets, dtype=torch.float32),
    }, data_dir / "chirp_data.pt")
    print(f"[INFO]: Saved {data_dir / 'chirp_data.pt'}")


if __name__ == "__main__":
    main()
