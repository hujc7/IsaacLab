# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""TorchScript I/O utilities."""

import torch

from ..assets import read_file


def load_torchscript_model(
    model_path: str, device: str = "cpu", *, extra_files: dict[str, str] | None = None
) -> torch.jit.ScriptModule:
    """Load an evaluation-mode TorchScript checkpoint through the shared local or remote asset reader.

    Args:
        model_path: TorchScript checkpoint path, local or remote.
        device: Device on which to load the module.
        extra_files: Optional mapping populated with embedded files, such as actuator metadata.

    Returns:
        The loaded TorchScript module in evaluation mode.
    """
    return torch.jit.load(read_file(model_path), map_location=device, _extra_files=extra_files).eval()
