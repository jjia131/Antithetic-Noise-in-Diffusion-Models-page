import argparse
from pathlib import Path
import sys
import os

import torch
from torchvision.transforms.functional import to_pil_image
from tqdm import trange

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.DDPM import DDPM_sampling
from src.DDIM import DDIM_sampling
from src.model import load_model


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', type=str, default='../output', help='Folder to store images')
    parser.add_argument('--epochs', type=int, default=16, help='Number of generating epochs. Total number of images generated will be epochs * batch_size = 1024 by default.')
    parser.add_argument('--batch_size', type=int, default=64, help='Number of images in each epoch. Total number of images generated will be epochs * batch_size = 1024 by default.')
    parser.add_argument('--device', type=str, default='cuda', help='Device that the generator runs on')
    parser.add_argument('--steps', type=int, default=1000, help='Total steps')
    parser.add_argument('--method', type=str, default='DDIM', help='Sampling method [DDIM, DDPM]')
    parser.add_argument('--inference_steps', type=int, default=50, help='DDIM inference steps (DDIM only)')
    parser.add_argument('--model', type=str, default='cifar10', help='Model to load [cifar10, church, celeba]')
    parser.add_argument('--group', type=str, default='pos', help='Sampling group [pos, neg, rand]')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--silence', action='store_false', help='Verbose mode')
    return parser.parse_args()

if __name__ == '__main__':
    args = get_args()
    device = torch.device(args.device)
    total_steps = args.steps
    inference_steps = args.inference_steps
    
    epochs = args.epochs
    batch_size = args.batch_size

    channel = 3
    if args.model == 'cifar10':
        model_id = 'google/ddpm-cifar10-32'
        image_size = 32
    elif args.model == 'church':
        model_id = 'google/ddpm-church-256'
        image_size = 256
    elif args.model == 'celeba':
        model_id = 'google/ddpm-celebahq-256'
        image_size = 256
    else:
        raise ValueError(f'Model {args.model} not recognized')

    model = load_model(model_id)
    group = args.group
    coef = 1

    assert args.method in ['DDIM', 'DDPM'], f'Unrecognized sampling method: {args.method}'

    if args.seed is None:
        args.seed = 37

    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir).joinpath(args.method, args.model, group + f'(seed={args.seed})')
    out_dir.mkdir(exist_ok=True, parents=True)

    for epoch in trange(epochs):
        noisy_images = torch.randn(
            batch_size,
            channel,
            image_size,
            image_size
        ).to(device)

        if group == 'neg':
            noisy_images = -noisy_images
            coef = -1

        if args.method == 'DDIM':
            generated_image, _, _ = DDIM_sampling(
                x_t=noisy_images,
                model=model,
                total_steps=total_steps,
                inference_steps=inference_steps,
                device=device,
                verbose=args.silence,
            )
        else:
            generated_image, _, _, _ = DDPM_sampling(
                noisy_images=noisy_images,
                model=model,
                total_steps=total_steps,
                device=device,
                coef=coef,
                verbose=args.silence,
            )

        if channel == 3:
            generated_image = ((generated_image + 1) * 127.5).type(torch.int32)

        for i in range(batch_size):
            to_pil_image(generated_image[i].to(torch.uint8)).save(
                out_dir.joinpath(f'epoch{epoch}batch{i}.png')
            )