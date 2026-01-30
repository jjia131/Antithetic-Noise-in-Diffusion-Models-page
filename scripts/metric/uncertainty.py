import os
import argparse
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import torch
import math

# --------------------------- Metric Functions --------------------------- #

def load_image(path):
    return Image.open(path).convert("RGB")

def prepare_for_tensor_metrics(image_np):
    tensor = torch.from_numpy(image_np).float() / 255
    tensor = tensor.permute(2, 0, 1)
    return tensor

def f_contrast(image):
    x = prepare_for_tensor_metrics(image)
    C, H, W = x.shape
    top = x[:, :H//2, :]
    bot = x[:, H//2:, :]
    return float(top.mean().item() - bot.mean().item()) * 100

def f_centroid(image):
    x = prepare_for_tensor_metrics(image)  # should return float32 in [0,1]
    C, H, W = x.shape
    grid_i = torch.arange(H, device=x.device)[:, None]
    grid_j = torch.arange(W, device=x.device)[None, :]
    mass = x.mean(dim=0)  # grayscale image

    total_mass = mass.sum()
    if total_mass == 0:
        return H // 2, W // 2  # fallback to center

    centroid_i = (grid_i * mass).sum() / total_mass
    centroid_j = (grid_j * mass).sum() / total_mass
    return float(centroid_i)

def find_mean(image):
    image = image.astype(np.float64)
    return np.mean(image)

def calculate_perceived_brightness(image):
    image = image.astype(np.float64)
    grayscale_image = np.dot(image[..., :3], [0.299, 0.587, 0.114])
    return np.mean(grayscale_image)

# --------------------------- CI Calculation --------------------------- #

def compute_ci(data):
    mean = np.mean(data)
    std = np.std(data, ddof=1)
    n = len(data)
    margin = 1.96 * std / np.sqrt(n)
    return mean, mean - margin, mean + margin, 2 * margin

# --------------------------- Argument Parser --------------------------- #

def parse_args():
    parser = argparse.ArgumentParser(description="Analyze diversity metrics of image groups.")
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['celeba', 'church', 'cifar10'], help='Dataset name')
    parser.add_argument('--base_path', type=str, default='../output/DDIM', help='Base directory containing image folders')
    parser.add_argument('--seed', type=int, required=True, help='Seed used for generation')
    parser.add_argument('--metric', type=str, default='mean', choices=['contrast', 'centroid', 'mean', 'brightness'], help='Metric to compute')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=80)
    return parser.parse_args()

# --------------------------- Metric Mapping --------------------------- #

metric_functions = {
    'contrast': lambda img: f_contrast(img),
    'centroid': lambda img: f_centroid(img),
    'mean': lambda img: find_mean(img),
    'brightness': lambda img: calculate_perceived_brightness(img),
}

# --------------------------- Main Script --------------------------- #

def main():
    args = parse_args()
    metric_func = metric_functions[args.metric]
    print(f"Using metric: {args.metric}")

    folders = {
        'neg': f'neg(seed={args.seed})',
        'pos': f'pos(seed={args.seed})',
        'rand1': f'rand(seed={args.seed + 1})',
        'rand2': f'rand(seed={args.seed + 2})'
    }

    base_path = Path(args.base_path) / args.dataset
    pos, neg, rand1, rand2 = [], [], [], []

    for epoch in tqdm(range(args.epochs)):
        for batch in range(args.batch_size):
            file_name = f'epoch{epoch}batch{batch}.png'
            try:
                imgs = {
                    key: np.array(load_image(base_path / folder / file_name))
                    for key, folder in folders.items()
                }
                pos.append(metric_func(imgs["pos"]))
                neg.append(metric_func(imgs["neg"]))
                rand1.append(metric_func(imgs["rand1"]))
                rand2.append(metric_func(imgs["rand2"]))

            except Exception as e:
                print(f"Skipping {file_name} due to error: {e}")
                continue

    # Aggregate scores
    agg_pos_neg = 0.5 * (np.array(pos) + np.array(neg))
    agg_rand = np.concatenate((np.array(rand1), np.array(rand2)))

    # CI and statistics
    mean_neg, ci_low_neg, ci_high_neg, ci_len_neg = compute_ci(agg_pos_neg)
    mean_rand, ci_low_rand, ci_high_rand, ci_len_rand = compute_ci(agg_rand)


    print(f"\n=== Results for {args.dataset.upper()} ({args.metric}) ===")
    print(f"Negated noise: {mean_neg:.4f}, CI: [{ci_low_neg:.4f}, {ci_high_neg:.4f}], Length: {ci_len_neg:.4f}")
    print(f"Random noise:  {mean_rand:.4f}, CI: [{ci_low_rand:.4f}, {ci_high_rand:.4f}], Length: {ci_len_rand:.4f}")


if __name__ == '__main__':
    main()
