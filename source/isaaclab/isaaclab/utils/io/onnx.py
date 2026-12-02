# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ONNX checkpoint preparation shared by Isaac Lab and Newton actuators."""

import io
import json
import tempfile
from typing import Any

import onnx
import torch
from onnx import helper

from ..assets import read_file
from .torchscript import load_torchscript_model


def export_onnx_model(model_path: str, metadata: dict[str, Any], batch: int = 3, device: str = "cpu") -> str:
    """Prepare a neural-actuator checkpoint as ONNX, preserving metadata and applying config overrides.

    TorchScript checkpoints are translated once at the configuration boundary. The ONNX model has dynamic batch
    axes, and a terminal torque squeeze becomes a flatten so a one-joint batch keeps a non-scalar output.

    Args:
        model_path: ONNX or TorchScript checkpoint path, local or remote.
        metadata: Actuator metadata overrides, including ``model_type`` and, for MLPs, ``input_idx``.
        batch: Example batch size for TorchScript export.
        device: Device used for TorchScript export.

    Returns:
        Temporary ONNX checkpoint path, retained for the process lifetime.
    """
    if model_path.endswith(".onnx"):
        model = onnx.load_model(read_file(model_path))
        props = {prop.key: prop.value for prop in model.metadata_props}
        metadata = {**json.loads(props.get("metadata", "{}")), **metadata}
    else:
        extra = {"metadata.json": ""}
        module = load_torchscript_model(model_path, device, extra_files=extra)
        metadata = {**json.loads(extra["metadata.json"] or "{}"), **metadata}
        batch = max(batch, 2)
        if metadata["model_type"] == "lstm":
            state = torch.zeros(module.lstm.num_layers, batch, module.lstm.hidden_size, device=device)
            metadata["batch_first"] = module.lstm.batch_first
            shape = (batch, 1, 2) if module.lstm.batch_first else (1, batch, 2)
            inputs = (torch.zeros(shape, device=device), (state, state))
            names, outputs = ["input", "h0", "c0"], ["torque", "h1", "c1"]
            axes = {
                "input": {0 if module.lstm.batch_first else 1: "batch"},
                "torque": {0: "batch"},
                **{name: {1: "batch"} for name in names[1:] + outputs[1:]},
            }
        else:
            inputs = (torch.zeros(batch, 2 * len(metadata["input_idx"]), device=device),)
            names, outputs = ["input"], ["torque"]
            axes = {name: {0: "batch"} for name in names + outputs}
        exported = io.BytesIO()
        torch.onnx.export(
            module, inputs, exported, input_names=names, output_names=outputs, dynamic_axes=axes, dynamo=False
        )
        model = onnx.load_model_from_string(exported.getvalue())
        props = {}
    if metadata["model_type"] == "lstm" and metadata["batch_first"]:
        original_name = model.graph.input[0].name
        input_name = original_name + "__sequence_first"
        model.graph.node.insert(0, helper.make_node("Transpose", [input_name], [original_name], perm=[1, 0, 2]))
        model.graph.input[0].CopyFrom(
            helper.make_tensor_value_info(input_name, onnx.TensorProto.FLOAT, [1, "batch", 2])
        )
        metadata["batch_first"] = False
    metadata.update(input_name=model.graph.input[0].name, output_name=model.graph.output[0].name)
    if metadata["model_type"] == "lstm":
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
    return checkpoint.name
