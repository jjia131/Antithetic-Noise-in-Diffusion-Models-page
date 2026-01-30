import argparse
import random
from warnings import warn
from pathlib import Path
import sys
import os

import pandas as pd
import torch
from diffusers import StableDiffusionPipeline
from tqdm import tqdm, trange

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.DDIM import latent_wrapper


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt', type=str, default=None, help='Single prompt')
    parser.add_argument('--prompt_file', type=str, default=None, help='Prompt file')
    parser.add_argument('--prompt_size', type=int, default=None, help='Number of prompts used')
    parser.add_argument('--out_dir', type=str, default='../output', help='Folder to store images')
    parser.add_argument('--epochs', type=int, default=1, help='Number of generating epochs. Total number of images generated will be epochs * batch_size = 1024 by default.')
    parser.add_argument('--batch_size', type=int, default=1, help='Number of images in each epoch. Total number of images generated will be epochs * batch_size = 1024 by default.')
    parser.add_argument('--device', type=str, default='cuda', help='Device that the generator runs on')
    parser.add_argument('--steps', type=int, default=1000, help='Total steps')
    parser.add_argument('--inference_steps', type=int, default=50, help='DDIM inference steps')
    parser.add_argument('--group', type=str, default='pos', help='Sampling group [pos, neg, rand]')
    parser.add_argument('--seed', type=int, default=37, help='Random seed for selecting part of prompt from file')
    parser.add_argument('--rseed', type=int, default=37, help='Random seed for initial latent')
    parser.add_argument('--silence', action='store_false', help='Verbose mode')
    return parser.parse_args()

if __name__ == '__main__':
    args = get_args()
    
    device = torch.device(args.device)
    total_steps = args.steps
    inference_steps = args.inference_steps

    pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5").to(device)

    epochs = args.epochs
    batch_size = args.batch_size

    if args.prompt_file is not None:
        if args.prompt is not None:
            warn('Prompt is ignored when prompt_file is set')
        df = pd.read_csv(args.prompt_file)
        prompt_list = list(df['caption'].dropna())

        if args.prompt_size is None or args.prompt_size < 1:
            args.prompt_size = len(prompt_list)
        args.prompt_size = min(args.prompt_size, len(prompt_list))

        random.seed(args.rseed)
        prompt_list = random.sample(prompt_list, k=args.prompt_size)
    elif args.prompt is not None:
        prompt_list = [args.prompt]
    else:
        raise ValueError('Either --prompt or --prompt_file must be set')

    random.seed(args.seed)
    group = args.group

    for prompt in tqdm(prompt_list):
        name = prompt[:30]
        prompt = [prompt] * batch_size
        negative_prompt = [''] * batch_size
        args.seed = random.randint(100, 1000000000)

        if args.seed is not None:
            if group == 'rand':
                args.seed += 1
            print(f'Using random seed {args.seed}')
            torch.manual_seed(args.seed)

        out_dir = Path(args.out_dir).joinpath('StableDiffusion', name.replace(' ', '-'), group + f'(seed={args.seed})')
        out_dir.mkdir(exist_ok=True, parents=True)

        for epoch in trange(epochs):
            random_latent = torch.randn((batch_size, 4, 64, 64), device=device)
            if group == 'neg':
                random_latent = -random_latent

            sample_image, prednoise_per_step, predx0_per_step, _ = latent_wrapper(
                model=pipe.unet,
                prompt=prompt,
                negative_prompt=negative_prompt,
                prompt_encoder=pipe._encode_prompt,
                start_latents=random_latent,
                total_steps=total_steps,
                inference_steps=inference_steps,
                inverse=False,
                device=device,
                verbose=args.silence,
                save_latent=True,
                save_pred_noise=True,
                save_pred_x0=True,
            )

            for i in range(batch_size):
                latent = sample_image[i].unsqueeze(0)

                with torch.no_grad():
                    decoded = pipe.decode_latents(latent)
                pil_image = pipe.numpy_to_pil(decoded)[0]

                # Save to disk
                pil_image.save(
                    out_dir.joinpath(f'epoch{epoch}batch{i}.png')
                )
