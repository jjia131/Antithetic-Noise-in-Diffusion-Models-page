#!/usr/bin/env python3
"""
Generate paired samples (pos/neg and rand1/rand2) from a NormFlows GLOW model
and save them under: <base_dir>/<class>/{pos,neg,rand1,rand2}/<batch>_<i>.png

Example:
    python norm_flow_generate.py \
        --batch_size 4 \
        --batch_num 25 \
        --device cuda:0
"""

# Import required packages
import os
import sys
from pathlib import Path
import argparse

import torch
import torchvision as tv
import numpy as np
import normflows as nf

from torchvision.utils import save_image

# ------------------------- CLI ------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(description="Generate image pairs with NormFlows model.")
    parser.add_argument(
        "--base_dir",
        type=str,
        default="output",
        help="Root directory to write outputs (class subfolders will be created).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Number of images to generate per batch.",
    )
    parser.add_argument(
        "--batch_num",
        type=int,
        default=25,
        help="Number of batches per class.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Torch device string (e.g., 'cuda:0' or 'cpu').",
    )
    return parser.parse_args()


def resolve_device(device_str: str) -> torch.device:
    """Resolve device string with CUDA availability fallback."""
    if device_str.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(device_str)
        else:
            print(f"[warn] CUDA not available; falling back to CPU.")
            return torch.device("cpu")
    return torch.device(device_str)


def main():
    args = parse_args()

    # Optional: keep project-style src path append (was in original snippet)
    sys.path.append(str(Path(__file__).parent.parent.joinpath("src").resolve()))
    base_path = Path(__file__).parent.parent.parent.resolve()  # kept as in original (unused)

    # --------------------- Model / Flow setup --------------------- #
    L = 3
    K = 16
    torch.manual_seed(30)

    input_shape = (3, 32, 32)
    n_dims = np.prod(input_shape)
    channels = 3
    # hidden_channels = 256
    hidden_channels = 512
    split_mode = "channel"
    scale = True
    num_classes = 10

    # Set up flows, distributions and merge operations
    q0 = []
    merges = []
    flows = []
    for i in range(L):
        flows_ = []
        for j in range(K):
            flows_ += [
                nf.flows.GlowBlock(
                    channels * 2 ** (L + 1 - i),
                    hidden_channels,
                    split_mode=split_mode,
                    scale=scale,
                )
            ]
        flows_ += [nf.flows.Squeeze()]
        flows += [flows_]
        if i > 0:
            merges += [nf.flows.Merge()]
            latent_shape = (
                input_shape[0] * 2 ** (L - i),
                input_shape[1] // 2 ** (L - i),
                input_shape[2] // 2 ** (L - i),
            )
        else:
            latent_shape = (
                input_shape[0] * 2 ** (L + 1),
                input_shape[1] // 2 ** L,
                input_shape[2] // 2 ** L,
            )
        q0 += [nf.distributions.ClassCondDiagGaussian(latent_shape, num_classes)]

    # Construct flow model with the multiscale architecture
    model = nf.MultiscaleFlow(q0, flows, merges)

    # Move model to device
    device = resolve_device(args.device)
    model = model.to(device)

    # Load checkpoint (path kept identical to original snippet)
    ckpt_path = f"ckpts/glow/{hidden_channels}-final.pth"
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt_path}'. "
            f"Please place the trained weights there or update the path."
        )
    model.load(ckpt_path)

    # --------------------- Generation loop --------------------- #
    out_root = Path(args.base_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    num_classes = 10
    batch_size = args.batch_size
    batch_num = args.batch_num

    with torch.no_grad():
        for clss in range(num_classes):
            # Create folders for this class
            class_dir = out_root / str(clss)
            pos_dir = class_dir / "pos"
            neg_dir = class_dir / "neg"
            rand1_dir = class_dir / "rand1"
            rand2_dir = class_dir / "rand2"

            pos_dir.mkdir(parents=True, exist_ok=True)
            neg_dir.mkdir(parents=True, exist_ok=True)
            rand1_dir.mkdir(parents=True, exist_ok=True)
            rand2_dir.mkdir(parents=True, exist_ok=True)

            y = torch.tensor([clss]).repeat(batch_size).to(device)

            for batch in range(batch_num):
                print(f"Generating for class {clss} (batch {batch+1}/{batch_num})...")
                pos_x, _, neg_x, _ = model.sample_pair(
                    num_samples=batch_size, y=y, temperature=None, neg=True
                )
                rand1_x, _, rand2_x, _ = model.sample_pair(
                    num_samples=batch_size, y=y, temperature=None, neg=False
                )

                pos_x_ = torch.clamp(pos_x, 0, 1)
                neg_x_ = torch.clamp(neg_x, 0, 1)
                rand1_x_ = torch.clamp(rand1_x, 0, 1)
                rand2_x_ = torch.clamp(rand2_x, 0, 1)

                for i in range(pos_x.size(0)):
                    # Diagnostics (kept exactly as in original)
                    print(
                        "PN",
                        i,
                        np.corrcoef(
                            pos_x_[i].cpu().numpy().flatten(),
                            neg_x_[i].cpu().numpy().flatten(),
                        )[0, 1],
                    )
                    print(
                        "RA",
                        i,
                        np.corrcoef(
                            rand1_x_[i].cpu().numpy().flatten(),
                            rand2_x_[i].cpu().numpy().flatten(),
                        )[0, 1],
                    )

                    pos_path = pos_dir / f"{batch}_{i}.png"
                    neg_path = neg_dir / f"{batch}_{i}.png"
                    rand1_path = rand1_dir / f"{batch}_{i}.png"
                    rand2_path = rand2_dir / f"{batch}_{i}.png"

                    print(pos_x_[i][0, 0, 0])
                    save_image(pos_x_[i], str(pos_path), normalize=True)
                    save_image(neg_x_[i], str(neg_path), normalize=True)
                    save_image(rand1_x_[i], str(rand1_path), normalize=True)
                    save_image(rand2_x_[i], str(rand2_path), normalize=True)


if __name__ == "__main__":
    main()
