import os
import argparse
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import torch
import math
from scipy.stats import t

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

def find_CI(all_estimates, verbose=True):
    K = all_estimates.shape[0]
    A = np.mean(all_estimates, axis=0)
    SD = np.std(all_estimates, axis=0, ddof=1)
    df = K - 1
    t_alpha = t.ppf(0.975, df)  # 95% CI
    margin = t_alpha * SD / np.sqrt(K)
    CI_lower = A - margin
    CI_upper = A + margin

    if verbose:
        print("95% Confidence Interval:")
        print("Mean: ", A)
        print("Margin: ", margin * 2)
        print("Lower:", CI_lower)
        print("Upper:", CI_upper)

    return A, CI_lower, CI_upper, margin * 2

# --------------------------- Argument Parser --------------------------- #

def parse_args():
    parser = argparse.ArgumentParser(description="Analyze QMC-generated image metrics.")
    parser.add_argument('--data_path', type=str, default='../output/DDIM', help='Path to QMC image folder')
    parser.add_argument('--metric', type=str, default='mean', choices=['contrast', 'centroid', 'mean', 'brightness'], help='Metric to compute')
    parser.add_argument('--seed', type=int, required=True, help='Seed used for generation')
    parser.add_argument('--repeats', type=int, default=50, help='Number of epoch folders (repeats)')
    parser.add_argument('--num_points', type=int, default=64, help='Number of images per repeat')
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

    all_estimates = []

    for epoch in tqdm(range(args.repeats), desc="Processing QMC samples"):
        scores = []
        for batch in range(args.num_points):
            file_name = f'epoch{epoch}batch{batch}.png'
            file_path = Path(args.data_path) / f'cifar10/qmc(seed={args.seed})'/ file_name
            try:
                img = np.array(Image.open(file_path).convert("RGB"))
                scores.append(metric_func(img))
            except Exception as e:
                print(f"Skipping {file_name} due to error: {e}")
                continue

        if scores:
            all_estimates.append(np.mean(scores))

    all_estimates = np.array(all_estimates)
    find_CI(all_estimates)


if __name__ == '__main__':
    main()
