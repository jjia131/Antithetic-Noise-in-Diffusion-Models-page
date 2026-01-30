import os
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

import pyiqa

def parse_args():
    parser = argparse.ArgumentParser(description="Compute similarity metrics between generated image pairs.")
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'celeba', 'church'], help='Dataset name')
    parser.add_argument('--base_path', type=str, default='../output/DDIM', help='Base directory for generated images')
    parser.add_argument('--seed', type=int, required=True, help='Seed used for generation')
    parser.add_argument('--metric', type=str, default='corr', choices=['lpips', 'ssim', 'corr'], help='Metric to use')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to run the metric model')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=80)
    return parser.parse_args()


def load_image(path):
    return Image.open(path).convert("RGB")


def init_metric(metric_name, device):
    if metric_name in ['lpips', 'ssim']:
        return pyiqa.create_metric(f'{metric_name}-vgg' if metric_name == 'lpips' else 'ssimc', device=device)
    return None


def compute_pairwise_metric(img_a, img_b, metric, use_numpy=False):
    if use_numpy:
        return np.corrcoef(img_a.flatten(), img_b.flatten())[0, 1]
    else:
        return metric(img_a, img_b).item()


def compute_summary_stats(data):
    return {
        "mean": np.mean(data),
        "min": np.min(data),
        "max": np.max(data),
        "25th_percentile": np.percentile(data, 25),
        "median": np.percentile(data, 50),
        "75th_percentile": np.percentile(data, 75),
    }
    

def main():
    args = parse_args()

    base_path = Path(args.base_path) / args.dataset
    folders = {
        'neg': f'neg(seed={args.seed})',
        'pos': f'pos(seed={args.seed})',
        'rand1': f'rand(seed={args.seed + 1})',
        'rand2': f'rand(seed={args.seed + 2})'
    }

    print(base_path)
    use_numpy = args.metric == 'corr'
    metric = init_metric(args.metric, args.device) if not use_numpy else None

    scores_pos_neg, scores_rand = [], []
    improvements = []
    for epoch in range(args.epochs):
        for batch in range(args.batch_size):
            file_name = f'epoch{epoch}batch{batch}.png'
            try:
                imgs = {k: load_image(base_path / v / file_name) for k, v in folders.items()}

                if use_numpy:
                    imgs_np = {k: np.array(imgs[k]) for k in imgs}
                    score1 = compute_pairwise_metric(imgs_np['pos'], imgs_np['neg'], None, use_numpy=True)
                    score2 = compute_pairwise_metric(imgs_np['rand1'], imgs_np['rand2'], None, use_numpy=True)
                else:
                    score1 = compute_pairwise_metric(imgs['pos'], imgs['neg'], metric)
                    score2 = compute_pairwise_metric(imgs['rand1'], imgs['rand2'], metric)

                scores_pos_neg.append(score1)
                scores_rand.append(score2)

                if score2 != 0:  # Avoid division by zero
                    improvement = (score1 - score2) / abs(score2)
                    improvements.append(improvement)
                    
            except FileNotFoundError:
                print(f"Missing file: {file_name}")
                continue

    # Summary
    stats_pos_neg = compute_summary_stats(scores_pos_neg)
    stats_rand = compute_summary_stats(scores_rand)

    print(f"\n=== Results for {args.dataset.upper()} using '{args.metric}' metric ===")
    print("POS-NEG:")
    for k, v in stats_pos_neg.items():
        print(f"{k.capitalize()}: {v:.4f}")

    print("\nRAND-RAND:")
    for k, v in stats_rand.items():
        print(f"{k.capitalize()}: {v:.4f}")


    avg_improvement = abs(np.mean(improvements))*100 if improvements else float('nan')
    print(f"\nAverage relative improvement (POS-NEG vs. RAND-RAND): {avg_improvement:.4f}")
if __name__ == '__main__':
    main()
