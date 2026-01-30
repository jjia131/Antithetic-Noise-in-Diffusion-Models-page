import argparse
from pathlib import Path

import torch
from torchvision.transforms.functional import to_pil_image

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.DDPM import DDPM_sampling
from src.DDIM import DDIM_sampling
from src.model import load_model

from scipy.stats import qmc, norm
from scipy import stats
from scipy.stats import t
import numpy as np

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datapath', type=str, default='../output/DDIM', help='Folder to store images')
    parser.add_argument('--repeats', type=int, default=50, help='Number of epoch folders (repeats)')
    parser.add_argument('--num_points', type=int, default=64, help='Number of images per repeat')
    parser.add_argument('--device', type=str, default='cuda', help='Device that the generator runs on')
    parser.add_argument('--steps', type=int, default=1000, help='Total steps')
    parser.add_argument('--inference_steps', type=int, default=50, help='DDIM inference steps (DDIM only)')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--verbose', type=bool, default=True, help='Random seed')
    return parser.parse_args()

if __name__ == '__main__':
    args = get_args()
    device = torch.device(args.device)
    print('Device:', device)
    total_steps = args.steps
    inference_steps = args.inference_steps
    
    repeats = args.repeats
    num_points = args.num_points

    channel = 3
    image_size = 32
    dim = image_size * image_size * channel
    eps = np.finfo(float).eps
    
    model_id = 'google/ddpm-cifar10-32'
    model = load_model(model_id)
    
    if args.seed is None:
        args.seed = 37

    data_path = Path(args.datapath).joinpath('cifar10', f'qmc(seed={args.seed})')
    data_path.mkdir(exist_ok=True, parents=True)

    torch.manual_seed(args.seed)

    for epoch in range(repeats):
        sobol_engine = qmc.Sobol(d=dim, scramble=True)
        samples = sobol_engine.random(n=num_points)
        uniform_samples = samples * (1 - eps)+ 0.5 * eps
        gaussian_samples = norm.ppf(samples)
    
        noisy_images = gaussian_samples.reshape((num_points, image_size, image_size, channel))
        noisy_images = torch.from_numpy(noisy_images).float().permute(0, 3, 1, 2).to(device)

        generated_image, _, _ = DDIM_sampling(
            x_t=noisy_images,
            model=model,
            total_steps=total_steps,
            inference_steps=inference_steps,
            device=device,
            verbose=args.verbose,
        )
        
        if channel == 3:
            generated_image = ((generated_image + 1) * 127.5).type(torch.int32)

        for i in range(num_points):
            to_pil_image(generated_image[i].to(torch.uint8)).save(
                data_path.joinpath(f'epoch{epoch}batch{i}.png')
            )