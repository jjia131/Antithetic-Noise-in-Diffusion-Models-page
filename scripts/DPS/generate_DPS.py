import os
import argparse
import yaml
import torch
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from functools import partial
from pathlib import Path

from guided_diffusion.condition_methods import get_conditioning_method
from guided_diffusion.measurements import get_noise, get_operator
from guided_diffusion.unet import create_model
from guided_diffusion.gaussian_diffusion import create_sampler
from data.dataloader import get_dataset, get_dataloader
from util.img_utils import clear_color, mask_generator
from util.logger import get_logger


def load_yaml(path):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_config', type=str, required=True)
    parser.add_argument('--diffusion_config', type=str, required=True)
    parser.add_argument('--task_config', type=str, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--name', type=str, required=True)
    parser.add_argument('--save_dir', type=str, default=None)
    args = parser.parse_args()

    assert args.save_dir is not None

    logger = get_logger()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    torch.manual_seed(args.seed)

    # Load configs
    model_config = load_yaml(args.model_config)
    diffusion_config = load_yaml(args.diffusion_config)
    task_config = load_yaml(args.task_config)

    # Load model
    model = create_model(**model_config).to(device).eval()

    # Measurement setup
    measure_config = task_config['measurement']
    operator = get_operator(device=device, **measure_config['operator'])
    noiser = get_noise(**measure_config['noise'])

    cond_config = task_config['conditioning']
    cond_method = get_conditioning_method(cond_config['method'], operator, noiser, **cond_config['params'])
    measurement_cond_fn = cond_method.conditioning

    sampler = create_sampler(**diffusion_config)
    sample_fn = partial(sampler.p_sample_loop, model=model, measurement_cond_fn=measurement_cond_fn)

    # Output paths
    out_path = Path(args.save_dir) / measure_config['operator']['name']
    (out_path / 'DDIM_input').mkdir(parents=True, exist_ok=True)
    (out_path / 'DDIM_recon').mkdir(exist_ok=True)

    # Load data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    dataset = get_dataset(
        name='ddim_inference',
        root='', ### load the data you need
        start_epoch=0,
        end_epoch=1,
        num_batches=80,
        transforms=transform
    )
    loader = get_dataloader(dataset, batch_size=1, num_workers=4, train=False)

    mask_gen = None
    if measure_config['operator']['name'] == 'inpainting':
        mask_gen = mask_generator(**measure_config['mask_opt'])

    for i, ref_img in enumerate(loader):
        logger.info(f"Generating sample {i}")
        ref_img = ref_img.to(device)

        if measure_config['operator']['name'] == 'inpainting':
            mask = mask_gen(ref_img)
            mask = mask[:, 0, :, :].unsqueeze(0)
            measurement_cond_fn = partial(cond_method.conditioning, mask=mask)
            sample_fn = partial(sampler.p_sample_loop, model=model, measurement_cond_fn=measurement_cond_fn)
            y = noiser(operator.forward(ref_img, mask=mask))
        else:
            y = noiser(operator.forward(ref_img))

        plt.imsave(out_path / 'DDIM_input' / f'{i}.png', clear_color(y))

        for j in range(50):
            x_start = torch.randn_like(ref_img).to(device)
            if args.name == 'neg':
                x_start = -x_start

            recon = sample_fn(x_start=x_start, measurement=y, record=False, save_root=out_path)
            save_name = f'{i}_{j}_{args.seed}_{args.name}.png'
            plt.imsave(out_path / 'DDIM_recon' / save_name, clear_color(recon))


if __name__ == '__main__':
    main()
