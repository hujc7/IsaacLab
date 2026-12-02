# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Neural network models for actuators.

Currently, the following models are supported:

* Multi-Layer Perceptron (MLP)
* Long Short-Term Memory (LSTM)

"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import warp as wp
from warp_nn.runtime import OnnxRuntime

from ..utils import index_fill_
from ..utils.types import ArticulationActions
from ..utils.warp.memory import make_clear_pair, make_masked_fill
from .actuator_kernels import scale_and_clip_torque, update_mlp_history, write_lstm_input
from .actuator_net_cfg import ActuatorNetLSTMCfg, ActuatorNetMLPCfg, resolve_network_config
from .actuator_pd import DCMotor


class _NetworkActuator(DCMotor):
    """A DC motor whose torque comes from a network that Warp-NN runs, so a Warp graph can record its compute.

    Warp kernels write into the base actuator's preallocated effort buffers through cached Warp views.
    """

    def __init__(
        self,
        cfg: ActuatorNetLSTMCfg | ActuatorNetMLPCfg,
        joint_names: list[str],
        joint_ids: slice | torch.Tensor,
        num_envs: int,
        device: str,
        *args,
        **kwargs,
    ):
        cfg = resolve_network_config(cfg, num_envs * len(joint_names), device)
        super().__init__(cfg, joint_names, joint_ids, num_envs, device, *args, **kwargs)
        self.network = OnnxRuntime(self.cfg.network_file, device=self._device)
        self._computed_effort = wp.from_torch(self.computed_effort)
        self._applied_effort = wp.from_torch(self.applied_effort)
        # Warp views of the motor limits the clip reads; the limits are written in place, so the views stay valid
        self._motor_limits = tuple(
            wp.from_torch(limit)
            for limit in (
                self._saturation_effort,
                self._vel_at_effort_lim,
                self.actuator_velocity_limit,
                self.actuator_effort_limit,
            )
        )

    def _apply_torque(
        self, control_action: ArticulationActions, torque: wp.array, joint_vel: torch.Tensor, torque_scale: float
    ) -> ArticulationActions:
        """Scale the network torque, clip it to the motor limits, and return it as the joint efforts."""
        wp.launch(
            scale_and_clip_torque,
            dim=(self._num_envs, self.num_joints),
            inputs=[
                torque.reshape((self._num_envs * self.num_joints,)),
                wp.from_torch(joint_vel),
                torque_scale,
                *self._motor_limits,
            ],
            outputs=[self._computed_effort, self._applied_effort],
            device=self._device,
        )
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


class ActuatorNetLSTM(_NetworkActuator):
    """Actuator model based on recurrent neural network (LSTM).

    Unlike the MLP implementation :cite:t:`hwangbo2019learning`, this class implements
    the learned model as a temporal neural network (LSTM) based on the work from
    :cite:t:`rudin2022learning`. This removes the need of storing a history as the
    hidden states of the recurrent network captures the history. The model is loaded
    from an ONNX file, or from a TorchScript file exported to ONNX, and runs with Warp-NN.

    Note:
        Only the desired joint positions are used as inputs to the network.
    """

    cfg: ActuatorNetLSTMCfg
    """The configuration of the actuator model."""

    def __init__(self, cfg: ActuatorNetLSTMCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)

        batch = self._num_envs * self.num_joints

        # an ONNX file keeps the names it was exported with: the input, the hidden state, then the cell state
        self._network_output_names = [spec.name for spec in self.network.outputs]

        # create buffers for the network input and the LSTM states, one row per (env, joint)
        num_layers, _, hidden_dim = self.network.inputs[1].shape
        self._network_input = wp.zeros((1, batch, 2), dtype=wp.float32, device=self._device)
        self._hidden_state = wp.zeros((num_layers, batch, hidden_dim), dtype=wp.float32, device=self._device)
        self._cell_state = wp.zeros_like(self._hidden_state)
        buffers = (self._network_input, self._hidden_state, self._cell_state)
        self._network_inputs = {spec.name: buffer for spec, buffer in zip(self.network.inputs, buffers)}
        # run the network once: Warp-NN allocates its outputs and loads its kernels, which a CUDA graph cannot record
        self.network.prepare(self._network_inputs)
        # Torch views of the buffers; the per-env views reshape without changing the memory layout
        self.sea_input = wp.to_torch(self._network_input).transpose(0, 1)
        self.sea_hidden_state = wp.to_torch(self._hidden_state)
        self.sea_cell_state = wp.to_torch(self._cell_state)
        layer_shape_per_env = (num_layers, self._num_envs, self.num_joints, hidden_dim)
        self.sea_hidden_state_per_env = self.sea_hidden_state.view(layer_shape_per_env)
        self.sea_cell_state_per_env = self.sea_cell_state.view(layer_shape_per_env)
        # Warp views of the states per env, (layers, envs, joints * hidden), for the masked reset
        self._states_per_env = tuple(
            state.reshape((num_layers, self._num_envs, -1)) for state in (self._hidden_state, self._cell_state)
        )

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | slice | None = None, env_mask: wp.array | None = None) -> None:
        # reset the hidden and cell states for the specified environments
        if env_mask is not None:
            for state in self._states_per_env:
                wp.launch(
                    make_masked_fill(state.dtype, 3),
                    dim=state.shape,
                    inputs=[0.0, None, env_mask, state],
                    device=self._device,
                )
        else:
            for state in (self.sea_hidden_state_per_env, self.sea_cell_state_per_env):
                index_fill_(state, env_ids, 0.0, dim=1)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # write the network input
        wp.launch(
            write_lstm_input,
            dim=(self._num_envs, self.num_joints),
            inputs=[wp.from_torch(control_action.joint_positions), wp.from_torch(joint_pos), wp.from_torch(joint_vel)],
            outputs=[self._network_input],
            device=self._device,
        )
        # run network inference; its new states are the ones the next step reads
        outputs = self.network(self._network_inputs)
        torque, hidden_state, cell_state = (outputs[name] for name in self._network_output_names)
        wp.copy(self._hidden_state, hidden_state)
        wp.copy(self._cell_state, cell_state)
        # clip the torque based on the motor limits
        return self._apply_torque(control_action, torque, joint_vel, 1.0)


class ActuatorNetMLP(_NetworkActuator):
    """Actuator model based on multi-layer perceptron and joint history.

    Many times the analytical model is not sufficient to capture the actuator dynamics, the
    delay in the actuator response, or the non-linearities in the actuator. In these cases,
    a neural network model can be used to approximate the actuator dynamics. This model is
    trained using data collected from the physical actuator and maps the joint state and the
    desired joint command to the produced torque by the actuator.

    This class implements the learned model as a neural network based on the work from
    :cite:t:`hwangbo2019learning`. The class stores the history of the joint positions errors
    and velocities which are used to provide input to the neural network. The model is loaded
    from an ONNX file, or from a TorchScript file exported to ONNX, and runs with Warp-NN.

    Note:
        Only the desired joint positions are used as inputs to the network.

    """

    cfg: ActuatorNetMLPCfg
    """The configuration of the actuator model."""

    def __init__(self, cfg: ActuatorNetMLPCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)

        history_length = max(self.cfg.input_idx) + 1
        # the history samples the network reads; negative indices count back from the oldest sample
        indices = [index % history_length for index in self.cfg.input_idx]

        # an ONNX file keeps the input and output names it was exported with
        self._network_output_name = self.network.outputs[0].name

        # create buffers for MLP history, newest sample first
        history_shape = (self._num_envs, history_length, self.num_joints)
        self._joint_pos_error_history = wp.zeros(history_shape, dtype=wp.float32, device=self._device)
        self._joint_vel_history = wp.zeros(history_shape, dtype=wp.float32, device=self._device)
        self._history_indices = wp.array(indices, dtype=wp.int32, device=self._device)
        # the network input, one row per (env, joint)
        input_shape = (self._num_envs * self.num_joints, 2 * len(indices))
        self._network_input = wp.zeros(input_shape, dtype=wp.float32, device=self._device)
        # run the network once: Warp-NN allocates its outputs and loads its kernels, which a CUDA graph cannot record
        self._network_inputs = {self.network.inputs[0].name: self._network_input}
        self.network.prepare(self._network_inputs)

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | slice | None = None, env_mask: wp.array | None = None) -> None:
        if env_mask is not None:
            shape = (self._num_envs, -1)
            position = self._joint_pos_error_history.reshape(shape)
            velocity = self._joint_vel_history.reshape(shape)
            wp.launch(
                make_clear_pair(wp.float32, 2),
                dim=position.shape,
                inputs=[env_mask, position, velocity],
                device=self._device,
            )
        else:
            for history in (self._joint_pos_error_history, self._joint_vel_history):
                index_fill_(wp.to_torch(history), env_ids, 0.0)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # move history queue by 1, update top of history and write the scaled network input
        wp.launch(
            update_mlp_history,
            dim=(self._num_envs, self.num_joints),
            inputs=[
                wp.from_torch(control_action.joint_positions),
                wp.from_torch(joint_pos),
                wp.from_torch(joint_vel),
                self._history_indices,
                self.cfg.pos_scale,
                self.cfg.vel_scale,
                self.cfg.input_order == "pos_vel",
            ],
            outputs=[self._joint_pos_error_history, self._joint_vel_history, self._network_input],
            device=self._device,
        )
        # run network inference
        torque = self.network(self._network_inputs)[self._network_output_name]
        # scale the torque and clip it based on the motor limits
        return self._apply_torque(control_action, torque, joint_vel, self.cfg.torque_scale)
