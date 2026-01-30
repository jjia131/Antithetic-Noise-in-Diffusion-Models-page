import torch
from tqdm import tqdm

from src.scheduler import load_scheduler


def DDPM_sampling(
        noisy_images,
        model,
        total_steps,
        scheduler_method='linear',
        device=torch.device('cuda:1'),
        save_noise = False,
        save_pred_noise = False,
        save_pred_x0 = False,
        coef=1,
        verbose=True,
):
    model.to(device)
    model.eval()

    # Only cumulative production used in DDIM
    beta, alpha, alpha_cumprod = load_scheduler(scheduler_method)
    beta = beta.to(device)
    alpha = alpha.to(device)
    alpha_cumprod = alpha_cumprod.to(device)

    ddpm_steps = torch.tensor(list(reversed(range(total_steps))), dtype=torch.int32, device=device)

    noise_per_step = []
    prednoise_per_step = []
    predx0_per_step = []

    # DDPM sampling
    with torch.no_grad():
        for i in tqdm(range(len(ddpm_steps)), disable=not verbose):
            curr_step = ddpm_steps[i]
            beta_curr = beta[curr_step]
            alpha_curr = alpha[curr_step]
            alpha_cumprod_curr = alpha_cumprod[curr_step]

            predicted_noise = model(noisy_images, curr_step).sample

            if save_pred_noise:
                prednoise_per_step.append(predicted_noise.cpu().numpy())

            if i == len(ddpm_steps) - 1:
                alpha_cumprod_prev = torch.tensor(1.0)
            else:
                alpha_cumprod_prev = alpha_cumprod[curr_step - 1]

            predicted_x0 = (noisy_images - torch.sqrt(1.0 - alpha_cumprod_curr) * predicted_noise) / torch.sqrt(
                alpha_cumprod_curr)
            predicted_x0 = predicted_x0.clamp(min=-1.0, max=1.0)

            noisy_images = (torch.sqrt(alpha_cumprod_prev) * beta_curr) / (
                        1 - alpha_cumprod_curr) * predicted_x0 + (
                                       torch.sqrt(alpha_curr) * (1 - alpha_cumprod_prev)) / (
                                       1 - alpha_cumprod_curr) * noisy_images

            sigma = torch.sqrt(beta_curr)
            if i != len(ddpm_steps) - 1:
                rand_noise = torch.randn_like(noisy_images, device=device)
                noisy_images +=  coef*rand_noise * sigma
                if save_noise:
                    noise_per_step.append(coef*rand_noise.cpu().numpy())

            if save_pred_x0:
                predx0_per_step.append(noisy_images.cpu().numpy())

    return noisy_images, prednoise_per_step, noise_per_step, predx0_per_step
