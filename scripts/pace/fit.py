# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

"""Identify actuator parameters of any robot from a chirp recording using MuJoCo (CPU) and CMA-ES.

Input : a MuJoCo XML with one position actuator per identified joint, and the recorded data
        ``data/<robot_name>/chirp_data.pt`` (see ``data_collection.py``).
Output: ``logs/pace/<robot_name>/<timestamp>/`` (tensorboard, ``mean_*.pt`` checkpoints, ``config.pt``)
        and ``identified.xml`` with the best parameters, in the same folder.

Example:
    python scripts/pace/fit.py --xml path/to/robot.xml --robot_name my_robot
"""

import argparse

import mujoco
import numpy as np
import torch

from pace_sim2real import CMAESOptimizer
from pace_sim2real.mujoco_backend import MujocoPaceSim
from pace_sim2real.utils import project_root

# ---------------------------------------------------------------------------------------------
# Parameter bounds (lower, upper) applied to every joint. Edit per robot if needed.
# ---------------------------------------------------------------------------------------------
BOUNDS = {
    "armature": (1e-5, 1.0),  # [kg m^2]
    "damping": (0.0, 7.0),  # viscous friction [Nm s/rad]
    "friction": (0.0, 0.5),  # static / Coulomb friction [Nm]
    "bias": (-0.1, 0.1),  # encoder bias [rad]
}


def actuated_joints(xml_path):
    """Joint names driven by an actuator, in actuator order."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    return [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]


def parse_args():
    parser = argparse.ArgumentParser(description="PACE system identification with MuJoCo.")
    parser.add_argument("--xml", type=str, required=True, help="Path to the robot MuJoCo XML.")
    parser.add_argument("--robot_name", type=str, required=True, help="Name used for the data and log folders.")
    parser.add_argument("--joints", type=str, nargs="+", default=None,
                        help="Joint names in data order (default: all actuated joints in XML order).")
    parser.add_argument("--data", type=str, default=None,
                        help="Recorded data (default: data/<robot_name>/chirp_data.pt).")
    parser.add_argument("--population", type=int, default=128, help="CMA-ES population (candidates per generation).")
    parser.add_argument("--max_iteration", type=int, default=200, help="Maximum number of generations.")
    parser.add_argument("--max_delay", type=int, default=10, help="Maximum delay in physics steps.")
    parser.add_argument("--sigma", type=float, default=0.5, help="Initial CMA-ES step size (normalized space).")
    parser.add_argument("--epsilon", type=float, default=None, help="Stop when (max - min) / min score < epsilon.")
    parser.add_argument("--kp", type=float, default=None, help="Override position gain (default: from XML).")
    parser.add_argument("--kv", type=float, default=None, help="Override velocity gain (default: from XML).")
    parser.add_argument("--threads", type=int, default=None, help="Rollout threads (default: all cores).")
    parser.add_argument("--save_interval", type=int, default=10, help="Checkpoint every N generations.")
    return parser.parse_args()


def main():
    args = parse_args()
    joint_order = args.joints or actuated_joints(args.xml)
    num_joints = len(joint_order)

    data_file = args.data or project_root() / "data" / args.robot_name / "chirp_data.pt"
    log_dir = project_root() / "logs" / "pace" / args.robot_name
    data = torch.load(data_file)
    time_data = data["time"].numpy()
    target_dof_pos = data["des_dof_pos"].numpy().astype(np.float64)
    measured_dof_pos = data["dof_pos"].to(torch.float32)
    if measured_dof_pos.shape[1] != num_joints:
        raise ValueError(f"Data has {measured_dof_pos.shape[1]} joints but {num_joints} are identified: {joint_order}")

    sim = MujocoPaceSim(args.xml, joint_order, args.population, max_delay_steps=args.max_delay,
                        kp=args.kp, kv=args.kv, num_threads=args.threads)
    substeps = int(round((time_data[1] - time_data[0]) / sim.dt))
    if substeps < 1 or abs(substeps * sim.dt - (time_data[1] - time_data[0])) > 1e-6:
        raise ValueError(f"Data sample time {time_data[1] - time_data[0]} is not a multiple of the "
                         f"model timestep {sim.dt}.")
    print(f"[INFO]: {num_joints} joints, kp={sim.kp.tolist()}, kv={sim.kv.tolist()}, "
          f"{target_dof_pos.shape[0]} samples, {substeps} physics step(s) per sample, {sim.num_threads} threads.")

    # parameter layout: armature, damping, friction, bias (num_joints each), delay
    bounds = torch.zeros((4 * num_joints + 1, 2))
    for k, name in enumerate(["armature", "damping", "friction", "bias"]):
        bounds[k * num_joints:(k + 1) * num_joints, 0] = BOUNDS[name][0]
        bounds[k * num_joints:(k + 1) * num_joints, 1] = BOUNDS[name][1]
    bounds[4 * num_joints, 1] = float(args.max_delay)

    opt = CMAESOptimizer(
        bounds=bounds,
        population_size=args.population,
        log_dir=log_dir,
        joint_order=joint_order,
        max_iteration=args.max_iteration,
        data=data,
        device="cpu",
        epsilon=args.epsilon,
        sigma=args.sigma,
        save_interval=args.save_interval,
        separate_dynamic_friction=False,  # MuJoCo has a single Coulomb friction term
    )

    initial_pos = measured_dof_pos[0].numpy().astype(np.float64)
    while True:
        sim.set_params(opt.sim_params.numpy())
        sim_dof_pos = sim.rollout(initial_pos, target_dof_pos, substeps=substeps)
        opt.tell_trajectory(torch.from_numpy(sim_dof_pos).to(torch.float32), measured_dof_pos)
        opt.evolve()
        if opt.finished():
            break

    best = opt.get_best_sim_params().numpy()
    out_xml = opt.writer.log_dir + "/identified.xml"
    sim.export_xml(out_xml, best)
    print(f"[INFO]: Best parameters written to {out_xml}")
    print("[INFO]: Encoder bias (not part of the XML):", dict(zip(joint_order, best[3 * num_joints:4 * num_joints].tolist())))
    opt.close()


if __name__ == "__main__":
    main()
