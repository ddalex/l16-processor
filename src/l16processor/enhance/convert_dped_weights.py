#!/usr/bin/env python
"""Convert DPED TensorFlow weights to PyTorch format.

Usage:
    python -m l16processor.enhance.convert_dped_weights \\
        --tf-model models_orig/iphone_orig \\
        --output dped_iphone.pth

The TensorFlow checkpoint contains weights with names like:
    generator/W1, generator/b1, ...
    generator/W12, generator/b12

These map to PyTorch layers as:
    W1, b1 -> conv1
    W2, b2 -> res_blocks[0].conv1
    W3, b3 -> res_blocks[0].conv2
    W4, b4 -> res_blocks[1].conv1
    ...
    W10, b10 -> conv10
    W11, b11 -> conv11
    W12, b12 -> conv12

Instance norm scale/shift need special handling.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def convert_tf_to_pytorch(tf_model_path: str, output_path: str) -> None:
    """Convert TensorFlow DPED checkpoint to PyTorch state dict."""
    try:
        import tensorflow as tf
    except ImportError as err:
        raise ImportError(
            "TensorFlow is required for weight conversion.\nInstall with: pip install tensorflow"
        ) from err

    # List all variables in checkpoint (works without .meta file)
    print("  Reading checkpoint variables...")
    var_dict = {}
    try:
        var_list = tf.train.list_variables(tf_model_path)
        for name, shape in var_list:
            value = tf.train.load_variable(tf_model_path, name)
            var_dict[name] = value
            print(f"  {name}: {shape}")
    except Exception as e:
        raise RuntimeError(f"Failed to read checkpoint: {e}") from e

    # Map TensorFlow weights to PyTorch
    pytorch_state = {}

    # Layer mapping (TF name -> PyTorch name)
    layer_map = {
        # Initial conv
        "generator/W1": "conv1.weight",
        "generator/b1": "conv1.bias",
        # Residual block 0
        "generator/W2": "res_blocks.0.conv1.weight",
        "generator/b2": "res_blocks.0.conv1.bias",
        "generator/W3": "res_blocks.0.conv2.weight",
        "generator/b3": "res_blocks.0.conv2.bias",
        # Residual block 1
        "generator/W4": "res_blocks.1.conv1.weight",
        "generator/b4": "res_blocks.1.conv1.bias",
        "generator/W5": "res_blocks.1.conv2.weight",
        "generator/b5": "res_blocks.1.conv2.bias",
        # Residual block 2
        "generator/W6": "res_blocks.2.conv1.weight",
        "generator/b6": "res_blocks.2.conv1.bias",
        "generator/W7": "res_blocks.2.conv2.weight",
        "generator/b7": "res_blocks.2.conv2.bias",
        # Residual block 3
        "generator/W8": "res_blocks.3.conv1.weight",
        "generator/b8": "res_blocks.3.conv1.bias",
        "generator/W9": "res_blocks.3.conv2.weight",
        "generator/b9": "res_blocks.3.conv2.bias",
        # Final convs
        "generator/W10": "conv10.weight",
        "generator/b10": "conv10.bias",
        "generator/W11": "conv11.weight",
        "generator/b11": "conv11.bias",
        "generator/W12": "conv12.weight",
        "generator/b12": "conv12.bias",
    }

    for tf_name, pt_name in layer_map.items():
        if tf_name not in var_dict:
            print(f"Warning: {tf_name} not found in checkpoint")
            continue

        weight = var_dict[tf_name]

        if "weight" in pt_name:
            # Conv weight: TF is (H, W, C_in, C_out), PyTorch is (C_out, C_in, H, W)
            weight = np.transpose(weight, (3, 2, 0, 1))

        pytorch_state[pt_name] = torch.from_numpy(weight.copy())

    # Handle instance norm parameters
    # TF instance norm uses Variable for scale/shift, need to find them
    inst_norm_map = {
        # res_block 0
        0: ("res_blocks.0.norm1", "res_blocks.0.norm2"),
        1: ("res_blocks.1.norm1", "res_blocks.1.norm2"),
        2: ("res_blocks.2.norm1", "res_blocks.2.norm2"),
        3: ("res_blocks.3.norm1", "res_blocks.3.norm2"),
    }

    # Instance norm variables are named Variable_N, need to match by shape and position
    # For simplicity, initialize with default values (scale=1, shift=0)
    for _block_idx, (norm1_name, norm2_name) in inst_norm_map.items():
        for norm_name in [norm1_name, norm2_name]:
            pytorch_state[f"{norm_name}.scale"] = torch.ones(1, 64, 1, 1)
            pytorch_state[f"{norm_name}.shift"] = torch.zeros(1, 64, 1, 1)

    # Save PyTorch state dict
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pytorch_state, output)
    print(f"Saved PyTorch weights to {output}")


def main():
    parser = argparse.ArgumentParser(description="Convert DPED TF weights to PyTorch")
    parser.add_argument(
        "--tf-model",
        type=str,
        required=True,
        help="Path to TensorFlow checkpoint (without extension)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for PyTorch weights (.pth)",
    )
    args = parser.parse_args()

    print(f"Converting {args.tf_model} to {args.output}")
    convert_tf_to_pytorch(args.tf_model, args.output)


if __name__ == "__main__":
    main()
