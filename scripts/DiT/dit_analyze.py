import os
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

import pyiqa

# ---------------------------- Class label sets ---------------------------- #
CLASS_SETS = {
    "all": [864, 484, 658, 491, 708, 19, 402, 783,
            234, 626, 512, 388, 149, 552, 919, 710,
            597, 540, 201, 49, 900, 574, 790, 320,
            207, 360, 387, 974, 88, 979, 417, 279],
    "1": [864, 484, 658, 491, 708, 19, 402, 783],
    "2": [234, 626, 512, 388, 149, 552, 919, 710],
    "3": [597, 540, 201, 49, 900, 574, 790, 320],
    "4": [207, 360, 387, 974, 88, 979, 417, 279],  # default
}

# ------------------------------- Argparse -------------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute similarity metrics between generated image pairs saved under output/<class>/<group>/{batch_idx}_{i}.png"
    )
    parser.add_argument('--class-set', type=str, default='1', choices=sorted(CLASS_SETS.keys()),
                        help='Predefined set of ImageNet class labels')
    parser.add_argument('--classes', type=int, nargs='*', default=None,
                        help='Explicit class labels (overrides --class-set if provided)')
    parser.add_argument('--base_path', type=str, default='output',
                        help='Root directory containing <class>/<group> folders')
    parser.add_argument('--metric', type=str, default='corr', choices=['lpips', 'ssim', 'corr'],
                        help='Metric to use')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device for metric model (if not corr)')
    parser.add_argument('--num_batches', type=int, default=25,
                        help='How many batch indices to scan (0..num_batches-1)')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='How many images per batch (i indices 0..batch_size-1)')
    parser.add_argument("--centralized",action="store_true", 
                        help="Subtract global scalar mean (per pair type) before corrcoef.")
    return parser.parse_args()

# ------------------------------- Helpers --------------------------------- #
def load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")
    
def load_vector(p: Path):
        img = load_image(p)
        return np.asarray(img, dtype=np.float32).reshape(-1)
def init_metric(metric_name: str, device: str):
    if metric_name == 'lpips':
        return pyiqa.create_metric('lpips-vgg', device=device)
    elif metric_name == 'ssim':
        return pyiqa.create_metric('ssimc', device=device)
    else:
        return None  # corr: numpy

def compute_pairwise_metric(img_a, img_b, metric, use_numpy=False, mean_image = None):
    if use_numpy:
        a = np.asarray(img_a, dtype=np.float32).reshape(-1)
        b = np.asarray(img_b, dtype=np.float32).reshape(-1)

        if mean_image is not None:
            a -= mean_image
            b -= mean_image
        # guard against constant arrays
        if a.std() == 0 or b.std() == 0:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])
    else:
        return float(metric(img_a, img_b).item())

def compute_summary_stats(data):
    arr = np.asarray(data, dtype=np.float64)
    return {
        "mean": np.mean(arr),
        "std": np.std(arr),
        "min": np.min(arr),
        "max": np.max(arr),
        "25th_percentile": np.percentile(arr, 25),
        "median": np.percentile(arr, 50),
        "75th_percentile": np.percentile(arr, 75),
        "count": int(arr.size),
    }

def compute_mean(class_dir: Path, batch_num: int, batch_size: int):
    groups_posneg = ("pos", "neg")
    groups_rand = ("rand1", "rand2")

    sum_posneg = None
    cnt_posneg = 0
    sum_rand = None
    cnt_rand = 0

    for b in range(batch_num):
        for i in range(batch_size):
            fname = f"{b}_{i}.png"

            # POS/NEG
            for g in groups_posneg:
                p = class_dir / g / fname
                if p.exists():
                    v = load_vector(p)
                    if sum_posneg is None:
                        sum_posneg = np.zeros_like(v, dtype=np.float64)
                    sum_posneg += v
                    cnt_posneg += 1

            # RAND
            for g in groups_rand:
                p = class_dir / g / fname
                if p.exists():
                    v = load_vector(p)
                    if sum_rand is None:
                        sum_rand = np.zeros_like(v, dtype=np.float64)
                    sum_rand += v
                    cnt_rand += 1

    posneg_mean = (sum_posneg / cnt_posneg).astype(np.float32) if cnt_posneg > 0 else None
    rand_mean   = (sum_rand   / cnt_rand).astype(np.float32)   if cnt_rand   > 0 else None

    return (
        None if posneg_mean is None else posneg_mean.flatten(),
        None if rand_mean   is None else rand_mean.flatten(),
    )

# --------------------------------- Main ---------------------------------- #
def main():
    args = parse_args()

    # choose classes
    if args.classes:
        classes = list(dict.fromkeys(int(c) for c in args.classes))  # de-dupe, keep order
    else:
        classes = CLASS_SETS[args.class_set]

    base_path = Path(args.base_path)

    # group folders
    groups = ['neg', 'pos', 'rand1', 'rand2']

    use_numpy = args.metric == 'corr'
    metric = init_metric(args.metric, args.device) if not use_numpy else None

    # global collectors (across all classes)
    all_scores_pos_neg = []
    all_scores_rand = []
    all_improvements = []

    print(f"Scanning base path: {base_path.resolve()}")
    print(f"Classes: {classes}")
    print(f"Metric: {args.metric}")

    for cls in classes:
        class_dir = base_path / str(cls)
        # per-class collectors
        scores_pos_neg = []
        scores_rand = []
        improvements = []

        posneg_mean = None
        rand_mean = None
        if args.centralized:
            posneg_mean, rand_mean = compute_mean(class_dir, args.num_batches, args.batch_size)
            
        for b in range(args.num_batches):
            for i in range(args.batch_size):
                file_name = f"{b}_{i}.png"
                try:
                    paths = {
                        g: class_dir / g / file_name
                        for g in groups
                    }
                    
                    imgs = {g: load_image(p) for g, p in paths.items()}
                    # compute metrics
                    score1 = compute_pairwise_metric(imgs['pos'], imgs['neg'], metric, use_numpy=use_numpy, mean_image = posneg_mean)
                    score2 = compute_pairwise_metric(imgs['rand1'], imgs['rand2'], metric, use_numpy=use_numpy, mean_image = rand_mean)

                    scores_pos_neg.append(score1)
                    scores_rand.append(score2)

                    if score2 != 0:
                        improvements.append((score1 - score2) / abs(score2))

                except FileNotFoundError:
                    # be quiet but informative enough
                    print(f"[class {cls}] missing {file_name} in one or more groups")
                    continue
                    
        # per-class summary
        if scores_pos_neg and scores_rand:
            stats_pos_neg = compute_summary_stats(scores_pos_neg)
            stats_rand = compute_summary_stats(scores_rand)
            avg_impr = (abs(np.mean(improvements)) * 100.0) if improvements else float('nan')

            print(f"\n=== Class {cls} using '{args.metric}' ===")
            print("POS-NEG:")
            for k, v in stats_pos_neg.items():
                if k == "count":
                    print(f"{k.capitalize()}: {v}")
                else:
                    print(f"{k.capitalize()}: {v:.4f}")
            print("\nRAND-RAND:")
            for k, v in stats_rand.items():
                if k == "count":
                    print(f"{k.capitalize()}: {v}")
                else:
                    print(f"{k.capitalize()}: {v:.4f}")
            print(f"\nAverage relative improvement (POS-NEG vs RAND-RAND): {avg_impr:.4f}")

            # accumulate to global
            all_scores_pos_neg.extend(scores_pos_neg)
            all_scores_rand.extend(scores_rand)
            all_improvements.extend(improvements)
        else:
            print(f"\n=== Class {cls} ===")
            print("No scores computed (files likely missing).")

    # global summary
    if all_scores_pos_neg and all_scores_rand:
        g_posneg = compute_summary_stats(all_scores_pos_neg)
        g_rand = compute_summary_stats(all_scores_rand)
        g_impr = (abs(np.mean(all_improvements)) * 100.0) if all_improvements else float('nan')

        print("\n================ Global Summary ================")
        print("POS-NEG:")
        for k, v in g_posneg.items():
            if k == "count":
                print(f"{k.capitalize()}: {v}")
            else:
                print(f"{k.capitalize()}: {v:.4f}")
        print("\nRAND-RAND:")
        for k, v in g_rand.items():
            if k == "count":
                print(f"{k.capitalize()}: {v}")
            else:
                print(f"{k.capitalize()}: {v:.4f}")
        print(f"\nAverage relative improvement (POS-NEG vs RAND-RAND): {g_impr:.4f}")
    else:
        print("\nNo global scores computed.")

if __name__ == '__main__':
    main()
