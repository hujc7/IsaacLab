# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import io
import json
import tempfile
from collections.abc import Iterable
from typing import TYPE_CHECKING, Literal

import onnx
import torch
from onnx import helper

from ..utils import configclass, replace
from ..utils.assets import read_file
from ..utils.io import load_torchscript_model
from .actuator_pd_cfg import DCMotorCfg

if TYPE_CHECKING:
    from .actuator_net import ActuatorNetLSTM, ActuatorNetMLP


@configclass
class ActuatorNetLSTMCfg(DCMotorCfg):
    """Configuration for LSTM-based actuator model."""

    class_type: type["ActuatorNetLSTM"] | str = "{DIR}.actuator_net:ActuatorNetLSTM"
    # we don't use stiffness and damping for actuator net
    stiffness = None
    damping = None

    network_file: str | None = None
    """Checkpoint path: an ONNX model (``.onnx``), or a TorchScript module exported to ONNX when the actuator loads.
    Required unless a USD actuator provides one (``use_newton_actuators`` only)."""

    batch_first: bool = True
    """Whether an ONNX source checkpoint takes ``(batch, 1, 2)`` input. False selects ``(1, batch, 2)``.

    Legacy TorchScript checkpoints declare their layout in the serialized LSTM. Resolved configs use sequence first.
    """

    def validate_config(self, *, require_network: bool = False) -> None:
        """Require a checkpoint when constructing an Isaac Lab network actuator."""
        if require_network and self.network_file is None:
            raise ValueError("network_file must be provided for the Isaac Lab neural actuator model.")


@configclass
class ActuatorNetMLPCfg(DCMotorCfg):
    """Configuration for MLP-based actuator model."""

    class_type: type["ActuatorNetMLP"] | str = "{DIR}.actuator_net:ActuatorNetMLP"
    # we don't use stiffness and damping for actuator net

    stiffness = None
    damping = None

    network_file: str | None = None
    """Checkpoint path: an ONNX model (``.onnx``), or a TorchScript module exported to ONNX when the actuator loads.
    Required unless a USD actuator provides one (``use_newton_actuators`` only)."""

    pos_scale: float | None = None
    """Scaling of the joint position errors input to the network."""
    vel_scale: float | None = None
    """Scaling of the joint velocities input to the network."""
    torque_scale: float | None = None
    """Scaling of the joint efforts output from the network."""

    input_order: Literal["pos_vel", "vel_pos"] | None = None
    """Order of the inputs to the network.

    The order can be one of the following:

    * ``"pos_vel"``: joint position errors followed by joint velocities
    * ``"vel_pos"``: joint velocities followed by joint position errors
    """

    input_idx: Iterable[int] | None = None
    """
    Indices of the actuator history buffer passed as inputs to the network.

    The index *0* corresponds to current time-step, while *n* corresponds to n-th
    time-step in the past. The allocated history length is `max(input_idx) + 1`.
    """

    def validate_config(self, *, require_network: bool = False) -> None:
        """Require MLP preprocessing settings together with a replacement checkpoint.

        Raises:
            ValueError: If metadata is configured without a checkpoint, or a supplied checkpoint lacks input settings.
        """
        metadata = {
            "input_order": self.input_order,
            "input_idx": self.input_idx,
            "pos_scale": self.pos_scale,
            "vel_scale": self.vel_scale,
            "torque_scale": self.torque_scale,
        }
        if require_network and self.network_file is None:
            raise ValueError("network_file must be provided for the Isaac Lab neural actuator model.")
        if self.network_file is None:
            if any(value is not None for value in metadata.values()):
                raise ValueError("network_file is required when configuring MLP checkpoint metadata.")
            return
        missing = [name for name, value in metadata.items() if value is None]
        if missing:
            raise ValueError(f"network_file requires MLP metadata fields: {', '.join(missing)}.")

        history_length = max(self.input_idx) + 1
        if min(self.input_idx) < -history_length:
            raise IndexError(f"MLP actuator history indices must be at least {-history_length}.")
        if self.input_order not in ("pos_vel", "vel_pos"):
            raise ValueError(
                f"Invalid input order for MLP actuator net: {self.input_order}. Must be 'pos_vel' or 'vel_pos'."
            )


def resolve_network_config(cfg: ActuatorNetLSTMCfg | ActuatorNetMLPCfg) -> ActuatorNetLSTMCfg | ActuatorNetMLPCfg:
    """Translate an authored actuator config to the metadata-bearing ONNX config consumed by either runtime.

    Legacy TorchScript export uses a fixed CPU example batch with dynamic batch axes. LSTM inputs become
    sequence first, and terminal torque squeezes become flattens so a one-joint batch keeps a non-scalar output.
    The authored configuration is left unchanged.
    """
    cfg.validate_config(require_network=True)
    is_mlp = isinstance(cfg, ActuatorNetMLPCfg)
    if is_mlp:
        metadata = dict(
            model_type="mlp",
            input_order=cfg.input_order,
            input_idx=list(cfg.input_idx),
            pos_scale=cfg.pos_scale,
            vel_scale=cfg.vel_scale,
            torque_scale=cfg.torque_scale,
        )
    else:
        metadata = {"model_type": "lstm", "batch_first": cfg.batch_first}
    if cfg.network_file.endswith(".onnx"):
        model = onnx.load_model(read_file(cfg.network_file))
        props = {prop.key: prop.value for prop in model.metadata_props}
        metadata = {**json.loads(props.get("metadata", "{}")), **metadata}
    else:
        extra = {"metadata.json": ""}
        module = load_torchscript_model(cfg.network_file, extra_files=extra)
        metadata = {**json.loads(extra["metadata.json"] or "{}"), **metadata}
        batch = 3  # A non-singleton example keeps legacy squeezes from specializing to scalars.
        if not is_mlp:
            state = torch.zeros(module.lstm.num_layers, batch, module.lstm.hidden_size, device="cpu")
            metadata["batch_first"] = module.lstm.batch_first
            shape = (batch, 1, 2) if module.lstm.batch_first else (1, batch, 2)
            inputs = (torch.zeros(shape, device="cpu"), (state, state))
            names, outputs = ["input", "h0", "c0"], ["torque", "h1", "c1"]
            axes = {
                "input": {0 if module.lstm.batch_first else 1: "batch"},
                "torque": {0: "batch"},
                **{name: {1: "batch"} for name in names[1:] + outputs[1:]},
            }
        else:
            inputs = (torch.zeros(batch, 2 * len(cfg.input_idx), device="cpu"),)
            names, outputs = ["input"], ["torque"]
            axes = {name: {0: "batch"} for name in names + outputs}
        exported = io.BytesIO()
        torch.onnx.export(
            module, inputs, exported, input_names=names, output_names=outputs, dynamic_axes=axes, dynamo=False
        )
        model = onnx.load_model_from_string(exported.getvalue())
        props = {}
    if not is_mlp and metadata["batch_first"]:
        original_name = model.graph.input[0].name
        input_name = original_name + "__sequence_first"
        model.graph.node.insert(0, helper.make_node("Transpose", [input_name], [original_name], perm=[1, 0, 2]))
        model.graph.input[0].CopyFrom(
            helper.make_tensor_value_info(input_name, onnx.TensorProto.FLOAT, [1, "batch", 2])
        )
        metadata["batch_first"] = False
    metadata.update(input_name=model.graph.input[0].name, output_name=model.graph.output[0].name)
    if not is_mlp:
        metadata.update(
            hidden_in_name=model.graph.input[1].name,
            cell_in_name=model.graph.input[2].name,
            hidden_out_name=model.graph.output[1].name,
            cell_out_name=model.graph.output[2].name,
        )
        dimensions = model.graph.input[1].type.tensor_type.shape.dim
        metadata.update(num_layers=dimensions[0].dim_value, hidden_size=dimensions[2].dim_value)
    torque = model.graph.output[0]
    for node in model.graph.node:
        if node.op_type == "Squeeze" and torque.name in node.output:
            node.op_type = "Flatten"
            del node.input[1:]
            del node.attribute[:]
            node.attribute.append(helper.make_attribute("axis", 1))
            torque.type.tensor_type.shape.ClearField("dim")
            torque.type.tensor_type.shape.dim.add().dim_param = "batch"
            torque.type.tensor_type.shape.dim.add().dim_value = 1
    onnx.helper.set_model_props(model, {**props, "metadata": json.dumps(metadata)})
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as checkpoint:
        onnx.save_model(model, checkpoint.name)
    if is_mlp:
        return replace(cfg, network_file=checkpoint.name)
    return replace(cfg, network_file=checkpoint.name, batch_first=False)
