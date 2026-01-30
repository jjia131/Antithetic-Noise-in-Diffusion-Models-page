#!/usr/bin/env python3
"""
Analyze correlations between generated image pairs saved under:
  <base_dir>/<class>/{pos,neg,rand1,rand2}/<batch>_<i>.png

It reports:
  - Per-class mean/std for POS-NEG and RAND1-RAND2 correlations
  - Global mean/std across all classes
  - Weighted (by sample count) per-class aggregates
  - Two t-tests:
      * Unpaired (all pairs pooled)
      * Paired over classes (class means vs class means)

Example:
  python norm_flow_analyze.py \
    --base_dir output \
    --batch_num 25 \
    --batch_size 4 \
    --centralized
"""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import ttest_ind, ttest_rel


# ------------------------- CLI ------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Analyze correlations of generated image pairs.")
    p.add_argument(
        "--base_dir",
        type=str,
        default="output",
        help="Root directory containing class subfolders with pos/neg/rand1/rand2 images.",
    )
    p.add_argument(
        "--batch_num",
        type=int,
        default=25,
        help="Number of batches per class (expects files named <batch>_<i>.png).",
    )
    p.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Number of images per batch (expects files named <batch>_<i>.png).",
    )
    p.add_argument(
        "--centralized",
        action="store_true",
        help="Subtract global scalar mean (per pair type) before corrcoef.",
    )
    return p.parse_args()


# ------------------------- IO helpers ------------------------- #
def load_image_as_vector(path: Path):
    """Load an image as (H,W,3) array in [0,1] and a flattened vector."""
    with Image.open(path) as im:
        img = im.convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr, arr.reshape(-1)


def discover_classes(base_dir: Path):
    """Return sorted list of numeric-named subfolders (class IDs)."""
    classes = []
    if base_dir.exists():
        for p in sorted(base_dir.iterdir(), key=lambda x: x.name):
            if p.is_dir():
                try:
                    _ = int(p.name)
                    classes.append(p.name)
                except ValueError:
                    continue
    return classes


# ------------------------- Centralization ------------------------- #
def compute_global_scalar_means(base_dir: Path, class_dir, batch_num: int, batch_size: int):
    groups_posneg = ("pos", "neg")
    groups_rand = ("rand1", "rand2")

    sum_posneg = 0.0
    cnt_posneg = 0
    sum_rand = 0.0
    cnt_rand = 0

    for b in range(batch_num):
        for i in range(batch_size):
            fname = f"{b}_{i}.png"
            # POS/NEG
            for g in groups_posneg:
                p = class_dir / g / fname
                if p.exists():
                    arr, _ = load_image_as_vector(p)
                    sum_posneg += arr
                    cnt_posneg += 1
            # RAND
            for g in groups_rand:
                p = class_dir / g / fname
                if p.exists():
                    arr, _ = load_image_as_vector(p)
                    sum_rand += arr
                    cnt_rand += 1

    posneg_mean = (sum_posneg / cnt_posneg) if cnt_posneg > 0 else None
    rand_mean = (sum_rand / cnt_rand) if cnt_rand > 0 else None
    return posneg_mean.flatten(), rand_mean.flatten()


# ------------------------- Stats helpers ------------------------- #
def weighted_mean_and_std(values, weights):
    values = np.array(values, dtype=np.float64)
    weights = np.array(weights, dtype=np.float64)
    if values.size == 0 or weights.sum() == 0:
        return np.nan, np.nan
    mean = np.average(values, weights=weights)
    var = np.average((values - mean) ** 2, weights=weights)
    return mean, np.sqrt(var)


# ------------------------- Main analysis ------------------------- #
def main():
    args = parse_args()
    base_dir = Path(args.base_dir)
    classes = discover_classes(base_dir)

    if not classes:
        print(f"[error] No numeric class folders found under: {base_dir}")
        return

    print(f"Base dir: {base_dir}")
    print(f"Classes discovered: {', '.join(classes)}")
    print(f"batch_num: {args.batch_num}, batch_size: {args.batch_size}")
    print(f"centralized: {args.centralized}")

    all_pos_neg_corr = []
    all_rand_rand_corr = []
    mean_pos_neg_corr = []
    mean_rand_rand_corr = []
    counts_pos = []
    counts_rand = []

    # Per-class loop
    for cls in classes:
        class_dir = base_dir / cls
        pos_dir = class_dir / "pos"
        neg_dir = class_dir / "neg"
        rand1_dir = class_dir / "rand1"
        rand2_dir = class_dir / "rand2"

        pos_neg_corr = []
        rand1_rand2_corr = []

        posneg_mean = rand_mean = None
        if args.centralized:
            posneg_mean, rand_mean = compute_global_scalar_means(
                base_dir, class_dir, args.batch_num, args.batch_size
            )

        for b in range(args.batch_num):
            for i in range(args.batch_size):
                fname = f"{b}_{i}.png"
                pos_path = pos_dir / fname
                neg_path = neg_dir / fname
                rand1_path = rand1_dir / fname
                rand2_path = rand2_dir / fname

                # Skip if any of the four images are missing for this index
                if not (pos_path.exists() and neg_path.exists() and rand1_path.exists() and rand2_path.exists()):
                    continue

                # Load
                _, pos_vec = load_image_as_vector(pos_path)
                _, neg_vec = load_image_as_vector(neg_path)
                _, rand1_vec = load_image_as_vector(rand1_path)
                _, rand2_vec = load_image_as_vector(rand2_path)

                # Skip degenerate vectors
                if (
                    pos_vec.size == 0
                    or neg_vec.size == 0
                    or rand1_vec.size == 0
                    or rand2_vec.size == 0
                ):
                    continue

                # Optional centralization
                if args.centralized:
                    if posneg_mean is not None:
                        pos_vec = pos_vec - posneg_mean
                        neg_vec = neg_vec - posneg_mean
                    if rand_mean is not None:
                        rand1_vec = rand1_vec - rand_mean
                        rand2_vec = rand2_vec - rand_mean

                # Correlations (guard NaNs / constant vectors)
                if np.std(pos_vec) > 0 and np.std(neg_vec) > 0:
                    cpn = np.corrcoef(pos_vec, neg_vec)[0, 1]
                    if not np.isnan(cpn):
                        pos_neg_corr.append(float(cpn))

                if np.std(rand1_vec) > 0 and np.std(rand2_vec) > 0:
                    cra = np.corrcoef(rand1_vec, rand2_vec)[0, 1]
                    if not np.isnan(cra):
                        rand1_rand2_corr.append(float(cra))

        # Per-class summary
        print(f"\n=== Class {cls} ===")
        if pos_neg_corr and rand1_rand2_corr:
            print(f"Count POS-NEG: {len(pos_neg_corr)}; RAND1-RAND2: {len(rand1_rand2_corr)}")
            print(f"POS-NEG mean: {np.mean(pos_neg_corr):.4f}  std: {np.std(pos_neg_corr):.4f}")
            print(f"RAND-RAND mean: {np.mean(rand1_rand2_corr):.4f}  std: {np.std(rand1_rand2_corr):.4f}")
        else:
            print("No valid pairs for this class (files missing or degenerate).")

        counts_pos.append(len(pos_neg_corr))
        counts_rand.append(len(rand1_rand2_corr))
        mean_pos_neg_corr.append(np.mean(pos_neg_corr) if pos_neg_corr else np.nan)
        mean_rand_rand_corr.append(np.mean(rand1_rand2_corr) if rand1_rand2_corr else np.nan)

        all_pos_neg_corr.extend(pos_neg_corr)
        all_rand_rand_corr.extend(rand1_rand2_corr)

    # Global pooled stats
    print("\n================ Global ================")
    print(len(all_pos_neg_corr))
    if all_pos_neg_corr and all_rand_rand_corr:
        print(f"POS-NEG mean: {np.mean(all_pos_neg_corr):.6f}  std: {np.std(all_pos_neg_corr):.6f}")
        print(f"RAND-RAND mean: {np.mean(all_rand_rand_corr):.6f}  std: {np.std(all_rand_rand_corr):.6f}")
        print(f"Counts: POS-NEG {len(all_pos_neg_corr)}; RAND-RAND {len(all_rand_rand_corr)}")
    else:
        print("Insufficient pooled data.")

    # Weighted per-class aggregates
    w_mean_pos, w_std_pos = weighted_mean_and_std(
        [m for m in mean_pos_neg_corr if not np.isnan(m)],
        [counts_pos[i] for i, m in enumerate(mean_pos_neg_corr) if not np.isnan(m)],
    )
    w_mean_rand, w_std_rand = weighted_mean_and_std(
        [m for m in mean_rand_rand_corr if not np.isnan(m)],
        [counts_rand[i] for i, m in enumerate(mean_rand_rand_corr) if not np.isnan(m)],
    )

    print("\n================ Weighted per-class aggregates ================")
    print(f"POS-NEG (weighted) mean: {w_mean_pos:.6f}  std: {w_std_pos:.6f}")
    print(f"RAND-RAND (weighted) mean: {w_mean_rand:.6f}  std: {w_std_rand:.6f}")

    # T-tests
    print("\n================ T-tests ================")

    t_stat, p_val = ttest_ind(all_pos_neg_corr, all_rand_rand_corr)
    print(f"Global T-statistic: {t_stat:.4f}, p-value: {p_val:.4e}")

    t_stat, p_val = ttest_rel(mean_pos_neg_corr, mean_rand_rand_corr)
    print(f"Per Class T-statistic: {t_stat:.4f}, p-value: {p_val:.4e}")


if __name__ == "__main__":
    main()
