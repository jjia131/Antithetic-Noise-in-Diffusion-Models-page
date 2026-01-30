"""
Generate DiT-XL-2 image batches for specified class labels.

Saves images into:
    output/<class_label>/<group>/{batch_idx}_{i}.png

Groups generated every run (no choice): pos, neg, rand1, rand2

Examples
--------
python dit_generate.py --class-set 1 --batch-size 1 --num-batches 2
"""

from __future__ import annotations
import argparse
from pathlib import Path
from typing import Iterable, List, Sequence

import torch
from torchvision.utils import save_image
from diffusers.models import AutoencoderKL
from tqdm import tqdm

from diffusion import create_diffusion
from download import find_model
from models import DiT_XL_2

# ---------------------------- Class label sets ---------------------------- #
CLASS_SETS = {
    "1": [864, 484, 658, 491, 708, 19, 402, 783],
    "2": [234, 626, 512, 388, 149, 552, 919, 710],
    "3": [597, 540, 201, 49, 900, 574, 790, 320],
    "4": [207, 360, 387, 974, 88, 979, 417, 279],  # matches your example
}

# ------------------------------- Utilities -------------------------------- #

def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

# ------------------------------ Core logic -------------------------------- #

@torch.inference_mode()
def run(
    classes: Sequence[int],
    out_root: Path,
    device: torch.device,
    image_size: int,
    vae_repo: str,
    steps: int,
    cfg: float,
    batch_size: int,
    num_batches: int
):
    latent_size = image_size // 8

    # Load model + VAE
    model = DiT_XL_2(input_size=latent_size).to(device)
    state_dict = find_model(f"DiT-XL-2-{image_size}x{image_size}.pt")
    model.load_state_dict(state_dict)
    model.eval()

    vae = AutoencoderKL.from_pretrained(vae_repo).to(device)

    diffusion = create_diffusion(str(steps))

    # for loop of classlabel
    for cls in classes:
        seed = cls
        torch.manual_seed(seed)
        print(f"Generating for class {cls}, using seed {seed}...")

        class_dir = out_root / str(cls)
        group_dirs = {
            "neg": class_dir / f"neg",
            "pos": class_dir / f"pos",
            "rand1": class_dir / f"rand1",
            "rand2": class_dir / f"rand2",
        }
        for p in group_dirs.values():
            ensure_dir(p)

        # Labels and CFG
        y = torch.full((batch_size,), cls, device=device)
        y_null = torch.full((batch_size,), 1000, device=device)
        y_full = torch.cat([y, y_null], dim=0)
        model_kwargs = dict(y=y_full, cfg_scale=cfg)

        def sample_and_decode(init_z: torch.Tensor) -> torch.Tensor:
            z_full = torch.cat([init_z, init_z], dim=0)
            samples = diffusion.ddim_sample_loop(
                model.forward_with_cfg,
                z_full.shape,
                z_full,
                clip_denoised=False,
                model_kwargs=model_kwargs,
                progress=False,
                device=device,
            )[:batch_size]
            decoded = vae.decode(samples / 0.18215).sample
            return decoded

        # for loop per num_batch -> generate a batch -> for loop per batch_size -> save image
        for b in tqdm(range(num_batches), desc=f"class {cls} :: batches"):
            # neg / pos share the same magnitude but opposite sign
            neg_z = torch.randn(batch_size, 4, latent_size, latent_size, device=device)
            pos_z = -neg_z

            # two independent random batches
            z1 = torch.randn(batch_size, 4, latent_size, latent_size, device=device)
            z2 = torch.randn(batch_size, 4, latent_size, latent_size, device=device)

            # decode all four groups for this batch index
            neg_dec = sample_and_decode(neg_z)
            pos_dec = sample_and_decode(pos_z)
            r1_dec  = sample_and_decode(z1)
            r2_dec  = sample_and_decode(z2)

            # save image per item in the batch
            for i in range(batch_size):
                save_image(neg_dec[i], group_dirs["neg"] / f"{b}_{i}.png",
                           normalize=True, value_range=(-1, 1))
                save_image(pos_dec[i], group_dirs["pos"] / f"{b}_{i}.png",
                           normalize=True, value_range=(-1, 1))
                save_image(r1_dec[i], group_dirs["rand1"] / f"{b}_{i}.png",
                           normalize=True, value_range=(-1, 1))
                save_image(r2_dec[i], group_dirs["rand2"] / f"{b}_{i}.png",
                           normalize=True, value_range=(-1, 1))

        total = batch_size * num_batches
        print(f"[class {cls}] Saved {total} images per group (seed={seed}).")

# --------------------------------- CLI ----------------------------------- #

def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate DiT-XL-2 image batches into output/<class>/<group>/",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Selection of classes
    parser.add_argument(
        "--class-set",
        choices=sorted(CLASS_SETS.keys()),
        default=1,
        help="Choose a predefined class label set.",
    )
    parser.add_argument(
        "--classes",
        type=int,
        nargs="*",
        default=None,
        help="Explicit class labels (overrides --class-set if provided).",
    )

    # Generation settings
    parser.add_argument("--steps", type=int, default=20, help="Number of DDIM sampling steps.")
    parser.add_argument("--batch-size", type=int, default=4, help="Images per batch.")
    parser.add_argument("--num-batches", type=int, default=25, help="Number of batches per class.")

    # Device and outputs
    parser.add_argument("--device", type=str, default="auto",
                        help='e.g. "auto", "cuda:0", "cuda:1", or "cpu".')
    parser.add_argument("--out-root", type=Path, default=None,
                        help="Output root dir. Default: output")

    return parser.parse_args(argv)

def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)

    # Pick classes
    if args.classes:
        classes: List[int] = list(dict.fromkeys(int(c) for c in args.classes))  # de-dupe
    else:
        classes = CLASS_SETS[args.class_set]

    if args.out_root is None:
        script_dir = Path(__file__).resolve().parent
        out_root = (script_dir / "output").resolve()
    else:
        out_root = args.out_root.resolve()

    print(f"Device: {device}")
    print(f"Classes: {classes}")
    print(f"Saving under: {out_root}/<class>/<group>/")

    run(
        classes=classes,
        out_root=out_root,
        device=device,
        image_size= 256,
        vae_repo= "stabilityai/sd-vae-ft-ema",
        steps=args.steps,
        cfg=4.0,
        batch_size=args.batch_size,
        num_batches=args.num_batches
    )

if __name__ == "__main__":
    main()
