# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

"""MuJoCo (CPU) backend for PACE system identification.

Works with any robot described by a MuJoCo XML whose joints are driven by *position* actuators
(``<position kp=... kv=...>``, or a ``<general>`` actuator with affine bias). The robot base should be
fixed (or welded), as during a chirp test on a gantry/stand, because only the listed joints are driven.

Parameter mapping (same layout as the Isaac Lab version, ``4 * num_joints + 1`` parameters):

* armature          -> ``dof_armature``
* viscous friction  -> ``dof_damping``
* static friction   -> ``dof_frictionloss`` (MuJoCo has a single Coulomb term, no separate dynamic friction)
* encoder bias      -> ``actuator_biasprm[0] = kp * bias``, i.e. ``tau = kp * (target - (q - bias)) - kd * dq``
* delay (sim steps) -> native MuJoCo actuator delay (``actuator_delay`` in seconds, with a history buffer)

All candidates are evaluated in a single multithreaded ``mujoco.rollout`` call.
"""

from __future__ import annotations

import copy
import os
import re

import mujoco
import numpy as np
from mujoco import rollout as mj_rollout


class MujocoPaceSim:
    def __init__(self, xml_path, joint_order, population, max_delay_steps=10, kp=None, kv=None, num_threads=None):
        """
        Args:
            xml_path: Path to the MuJoCo XML of the robot.
            joint_order: Joint names, in the order used by the recorded data.
            population: Number of parameter candidates evaluated in parallel.
            max_delay_steps: Largest delay (in physics steps) that can be represented.
            kp, kv: Optional PD gain overrides (scalar or per joint). Default: read from the XML actuators.
            num_threads: Rollout threads (default: all CPU cores).
        """
        self.joint_order = list(joint_order)
        self.population = population
        self.max_delay_steps = max_delay_steps
        self.num_threads = num_threads or os.cpu_count() or 1

        spec = mujoco.MjSpec.from_file(str(xml_path))
        self._joint_to_actuator = {}
        for actuator in spec.actuators:
            self._joint_to_actuator[actuator.target] = actuator
        for name in self.joint_order:
            actuator = self._joint_to_actuator.get(name)
            if actuator is None:
                raise ValueError(f"Joint '{name}' has no actuator in {xml_path}.")
            # history buffer needed for the native actuator delay
            actuator.nsample = max_delay_steps + 2
            actuator.delay = 0.0
        self.base_model = spec.compile()
        self.spec = spec
        self.dt = self.base_model.opt.timestep

        m = self.base_model
        self.joint_ids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_order])
        if np.any(self.joint_ids < 0):
            raise ValueError(f"Unknown joint names in {self.joint_order}.")
        self.qpos_adr = m.jnt_qposadr[self.joint_ids]
        self.dof_adr = m.jnt_dofadr[self.joint_ids]
        self.act_ids = np.array([int(np.where(m.actuator_trnid[:, 0] == j)[0][0]) for j in self.joint_ids])

        if np.any(m.actuator_gaintype[self.act_ids] != mujoco.mjtGain.mjGAIN_FIXED) or np.any(
            m.actuator_biastype[self.act_ids] != mujoco.mjtBias.mjBIAS_AFFINE
        ):
            raise ValueError("PACE needs position actuators (fixed gain, affine bias), e.g. <position kp=.. kv=..>.")
        self.kp = np.broadcast_to(m.actuator_gainprm[self.act_ids, 0] if kp is None else np.asarray(kp, float),
                                  (len(self.joint_order),)).copy()
        self.kv = np.broadcast_to(-m.actuator_biasprm[self.act_ids, 2] if kv is None else np.asarray(kv, float),
                                  (len(self.joint_order),)).copy()

        self.models = [copy.copy(self.base_model) for _ in range(population)]
        self._data = [mujoco.MjData(self.base_model) for _ in range(self.num_threads)]
        self._init_data = mujoco.MjData(self.base_model)
        self.num_joints = len(self.joint_order)

    def set_params(self, params):
        """Write a (population, 4 * num_joints + 1) parameter array into the model copies."""
        params = np.asarray(params, dtype=np.float64)
        J = self.num_joints
        self.armature = params[:, 0:J]
        self.damping = params[:, J:2 * J]
        self.friction = params[:, 2 * J:3 * J]
        self.bias = params[:, 3 * J:4 * J]
        self.delay_steps = np.clip(np.floor(params[:, 4 * J]).astype(int), 0, self.max_delay_steps)
        for i, m in enumerate(self.models):
            m.dof_armature[self.dof_adr] = self.armature[i]
            m.dof_damping[self.dof_adr] = self.damping[i]
            m.dof_frictionloss[self.dof_adr] = self.friction[i]
            m.actuator_gainprm[self.act_ids, 0] = self.kp
            m.actuator_biasprm[self.act_ids, 0] = self.kp * self.bias[i]
            m.actuator_biasprm[self.act_ids, 1] = -self.kp
            m.actuator_biasprm[self.act_ids, 2] = -self.kv
            m.actuator_delay[self.act_ids] = self.delay_steps[i] * self.dt

    def _initial_states(self, initial_pos, first_target):
        """Initial mjData state per candidate: encoder-frame position plus bias, delay history filled with the first target."""
        d = self._init_data
        m0 = self.base_model
        n_state = mujoco.mj_stateSize(m0, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        states = np.zeros((self.population, n_state))
        other_ctrl = np.zeros(m0.nu)
        for a in range(m0.nu):
            if m0.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
                other_ctrl[a] = m0.qpos0[m0.jnt_qposadr[m0.actuator_trnid[a, 0]]]
        ctrl0 = other_ctrl.copy()
        ctrl0[self.act_ids] = first_target
        for i, m in enumerate(self.models):
            mujoco.mj_resetData(m, d)
            d.qpos[self.qpos_adr] = initial_pos + self.bias[i]
            d.ctrl[:] = ctrl0
            for a in self.act_ids:
                n_sample = m.actuator_history[a, 0]
                mujoco.mj_initCtrlHistory(m, d, a, None, np.full((n_sample, 1), ctrl0[a]))
            mujoco.mj_forward(m, d)
            mujoco.mj_getState(m, d, states[i], mujoco.mjtState.mjSTATE_FULLPHYSICS)
        return states, other_ctrl

    def rollout(self, initial_pos, target_pos, substeps=1):
        """Simulate all candidates on the same target trajectory.

        Args:
            initial_pos: (num_joints,) measured joint positions at t=0.
            target_pos: (T, num_joints) commanded joint positions, one per data sample.
            substeps: physics steps per data sample (data dt / model timestep).

        Returns:
            (population, T, num_joints) joint positions in the encoder frame *including* bias, sampled
            before the command of each step is applied (same convention as the Isaac Lab version).
        """
        steps = target_pos.shape[0]
        states, other_ctrl = self._initial_states(np.asarray(initial_pos), np.asarray(target_pos)[0])
        ctrl = np.tile(other_ctrl, (steps * substeps, 1))
        ctrl[:, self.act_ids] = np.repeat(np.asarray(target_pos), substeps, axis=0)
        ctrl = np.tile(ctrl, (self.population, 1, 1))
        state, _ = mj_rollout.rollout(self.models, self._data, states, ctrl, persistent_pool=True)
        qpos = state[:, :, 1 + self.qpos_adr]  # state layout: time, qpos, qvel, ...
        after = qpos[:, substeps - 1::substeps]  # position after each data sample
        before = np.concatenate([states[:, None, 1 + self.qpos_adr], after[:, :-1]], axis=1)
        return before

    def export_xml(self, path, params):
        """Write a copy of the robot XML with the identified parameters (bias is a sensor offset, not in the XML)."""
        params = np.asarray(params, dtype=np.float64).reshape(-1)
        J = self.num_joints
        for k, name in enumerate(self.joint_order):
            joint = self.spec.joint(name)
            joint.armature = params[k]
            damping = np.array(joint.damping, dtype=np.float64).reshape(-1)
            damping[0] = params[J + k]
            joint.damping = damping
            joint.frictionloss = params[2 * J + k]
            actuator = self._joint_to_actuator[name]
            actuator.delay = float(int(params[4 * J]) * self.dt)
        xml = self.spec.to_xml()
        # Newer MuJoCo serializes position actuators as <general input="pos" ...>. The `input` attribute is
        # unknown to older MuJoCo versions (schema error), and is implied there, so drop it for portability.
        xml = re.sub(r"(<general\b[^>]*?)\s+input=\"[^\"]*\"", r"\1", xml)
        with open(path, "w") as f:
            f.write(xml)
