import os
import json
import tqdm
import torch
import matplotlib.pyplot as plt
import numpy as np

from guided_diffusion.script_util import create_model

from skimage.metrics import peak_signal_noise_ratio
from pathlib import Path

from physics.ct import CT
from physics.mri import SinglecoilMRI_comp, MulticoilMRI
from utils import CG, clear, get_mask, nchw_comp_to_real, real_to_nchw_comp, normalize_np, get_beta_schedule
from functools import partial



class Diffusion(object):
    def __init__(self, args, config, device=None):
        self.args = args
        self.args.image_folder = Path(self.args.image_folder)
        for t in ["input", "recon", "label"]:
            (self.args.image_folder / t / self.args.group).mkdir(exist_ok=True, parents=True)
        self.config = config
        if device is None:
            device = (
                torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        self.device = device

        self.model_var_type = config.model.var_type
        betas = get_beta_schedule(
            beta_schedule=config.diffusion.beta_schedule,
            beta_start=config.diffusion.beta_start,
            beta_end=config.diffusion.beta_end,
            num_diffusion_timesteps=config.diffusion.num_diffusion_timesteps,
        )
        betas = self.betas = torch.from_numpy(betas).float().to(self.device)
        self.num_timesteps = betas.shape[0]

        alphas = 1.0 - betas
        alphas_cumprod = alphas.cumprod(dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1).to(device), alphas_cumprod[:-1]], dim=0
        )
        self.alphas_cumprod_prev = alphas_cumprod_prev
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        if self.model_var_type == "fixedlarge":
            self.logvar = betas.log()
        elif self.model_var_type == "fixedsmall":
            self.logvar = posterior_variance.clamp(min=1e-20).log()

    def sample(self):
        config_dict = vars(self.config.model)
        model = create_model(**config_dict)
        ckpt = os.path.join(self.args.exp, "vp", self.args.ckpt_load_name)
        
        model.load_state_dict(torch.load(ckpt, map_location=self.device))
        print(f"Model ckpt loaded from {ckpt}")
        model.to(self.device)
        model.eval()

        print('Run DDS.',
            f'{self.args.T_sampling} sampling steps.',
            f'Task: {self.args.deg}.'
            )
        self.dds(model)
            
            
    def dds(self, model):            
        args, config = self.args, self.config
        print(f"Dataset path: {self.args.dataset_path}")
        root = Path(self.args.dataset_path)
        
        # parameters to be moved to args
        Nview = self.args.Nview
        
        # read all data
        if "MRI" in args.deg:
            fname_list = sorted(os.listdir(root / "slice"))
            fname_mps_list = sorted(os.listdir(root / "mps"))
        else:
            try:
                fname_list = os.listdir(root)
                fname_list = sorted(fname_list, key=lambda x: float(x.split(".")[0]))
            except ValueError:
                print("files could not be sorted. Continue")
        
        all_img = []

        if self.args.deg == "SV-CT":
            A_funcs = CT(img_width=256, radon_view=self.args.Nview, uniform=True, circle=False, device=config.device)
        elif self.args.deg == "LA-CT":
            A_funcs = CT(img_width=256, radon_view=self.args.Nview, uniform=False, circle=False, device=config.device)
        
        A = lambda z: A_funcs.A(z)
        Ap = lambda z: A_funcs.A_dagger(z)
        
        print("Total", len(fname_list))
        for idx, fname in enumerate(fname_list):    
            # Set random seeds
            torch.manual_seed(idx)
            np.random.seed(idx)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(idx) 
            
            if "MRI" in args.deg:
                filename = Path(root) / "slice" / fname
                filename_mps = Path(root) / "mps" / fname
                x_orig = torch.from_numpy(np.load(filename))
            else:
                x_orig = torch.from_numpy(np.load(os.path.join(root, fname), allow_pickle=True))
            
            # For MRI, we have to redefine the forward operator for every slice,
            # as we have different sensitivity maps for multi-coil MRI.
            if args.deg == "MRI-single":
                mask = get_mask(torch.zeros([1, 1, config.data.image_size, config.data.image_size]), config.data.image_size, 
                                config.sampling.batch_size, type=args.mask_type,
                                acc_factor=args.acc_factor, center_fraction=args.center_fraction)
                mask = mask.to(self.device)
                A_funcs = SinglecoilMRI_comp(config.data.image_size, mask)
            elif args.deg == "MRI-multi":
                mask = get_mask(torch.zeros([1, 1, config.data.image_size, config.data.image_size]), config.data.image_size, 
                                config.sampling.batch_size, type=args.mask_type,
                                acc_factor=args.acc_factor, center_fraction=args.center_fraction)
                mask = mask.to(self.device)
                mps = torch.from_numpy(np.load(filename_mps))
                Ncoil, _, _ = mps.shape
                mps = mps.view(1, Ncoil, config.data.image_size, config.data.image_size).to(config.device)
                A_funcs = MulticoilMRI(config.data.image_size, mask, mps)
            A = lambda z: A_funcs.A(z)
            AT = lambda z: A_funcs.AT(z)
            Ap = lambda z: A_funcs.A_dagger(z)

            h, w = x_orig.shape
            x_orig = x_orig.view(1, 1, h, w)
            x_orig = x_orig.to(self.device)
            y = A(x_orig)
            Apy = Ap(y)
            ATy = AT(y)
            
            Apy_sv = clear(Apy)
            plt.imsave(str(self.args.image_folder / "input" / self.args.group / f"{str(idx).zfill(3)}.png"), np.abs(Apy_sv), cmap='gray')
            np.save(str(self.args.image_folder / "input" / self.args.group /f"{str(idx).zfill(3)}.npy"), np.abs(Apy_sv))
            # np.save(str(self.args.image_folder / "input" / self.args.group /f"{str(idx).zfill(3)}_apy.npy"), np.abs(Apy.detach().cpu().numpy()))
            
            x_orig_sv = clear(x_orig)
            plt.imsave(str(self.args.image_folder / "label" / f"{str(idx).zfill(3)}.png"), np.abs(x_orig_sv), cmap='gray')
            np.save(str(self.args.image_folder / "label" / self.args.group /f"{str(idx).zfill(3)}.npy"), np.abs(x_orig_sv))
            
            def Acg_noise(x, gamma):
                return x + gamma * AT(A(x))
            
            def Acg(x):
                return AT(A(x))
            
            if self.args.sigma_y == 0.0:
                Acg_fn = Acg
                bcg = AT(y)
                if "MRI" in args.deg:
                    bcg = real_to_nchw_comp(bcg)
            else:
                Acg_fn = partial(Acg_noise, gamma=self.args.gamma)
                bcg = AT(y)

            # Set random seeds
            torch.manual_seed(args.seed + idx)
            np.random.seed(args.seed + idx)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed+ idx)
            
            # psnr_list = []
            for epoch in tqdm.tqdm(range(self.args.epoch_numbers)):
                # init x_T
                x = torch.randn(
                    x_orig.shape[0],
                    config.data.channels,
                    config.data.image_size,
                    config.data.image_size,
                    device=self.device,
                )
                if self.args.use_neg:
                    x = -x
            
                with torch.no_grad():
                    skip = config.diffusion.num_diffusion_timesteps//args.T_sampling
                    n = x.size(0)
                    x0_preds = []
                    xs = [x]
                    
                    # generate time schedule
                    times = range(0, 1000, skip)
                    times_next = [-1] + list(times[:-1])
                    times_pair = zip(reversed(times), reversed(times_next))
                    
                    # reverse diffusion sampling
                    for i, j in times_pair:
                        t = (torch.ones(n) * i).to(x.device)
                        next_t = (torch.ones(n) * j).to(x.device)
                        
                        at = compute_alpha(self.betas, t.long())
                        at_next = compute_alpha(self.betas, next_t.long())
                        
                        xt = xs[-1].to(self.device)
                        
                        # 0. NFE
                        et = model(xt, t)
                        et = et[:, :et.size(1)//2]
    
                        # 1. Tweedie
                        x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
                        
                        if "MRI" in args.deg:
                            x_sv = clear(real_to_nchw_comp(x0_t))
                        else:
                            x_sv = clear(x0_t)
                        # plt.imsave(str(self.args.image_folder / "recon" / f"progress" / f"reco_{str(j).zfill(3)}.png"), np.abs(x_sv), cmap='gray')
                        # 2. CG
                        if self.args.sigma_y == 0.0:
                            if "MRI" in args.deg:
                                x0_t = real_to_nchw_comp(x0_t)
                            if args.deg.lower() == "mri-single":
                                x0_t_hat = x0_t - Ap(A(x0_t) - y)
                            else:
                                x0_t_hat = CG(Acg_fn, bcg, x0_t, n_inner=self.args.CG_iter)
                            if "MRI" in args.deg:
                                x0_t_hat = nchw_comp_to_real(x0_t_hat)
                        else:
                            bcg = x0_t + args.gamma * AT(y)
                            if "MRI" in args.deg:
                                x0_t = real_to_nchw_comp(x0_t)
                                bcg = real_to_nchw_comp(bcg)
                            if args.deg.lower() == "mri-single":
                                x0_t_hat = x0_t - Ap(A(x0_t) - y)
                            else:
                                x0_t_hat = CG(Acg_fn, bcg, x0_t, n_inner=self.args.CG_iter)
                            if "MRI" in args.deg:
                                x0_t_hat = nchw_comp_to_real(x0_t_hat)
    
                        eta = self.args.eta
    
                        c1 = (1 - at_next).sqrt() * eta
                        c2 = (1 - at_next).sqrt() * ((1 - eta ** 2) ** 0.5)
    
                        # DDIM sampling
                        if j != 0:
                            xt_next = at_next.sqrt() * x0_t_hat + c1 * torch.randn_like(x0_t_hat) + c2 * et
                        # Final step
                        else:
                            xt_next = x0_t_hat
    
                        x0_preds.append(x0_t.to('cpu'))
                        xs.append(xt_next.to('cpu'))
                    x = xs[-1]
                
                if "MRI" in args.deg:
                    x_sv = clear(real_to_nchw_comp(x))
                else:
                    x_sv = clear(x)
                plt.imsave(str(self.args.image_folder / "recon" / f"{str(idx).zfill(3)}_{epoch}.png"), np.abs(x_sv), cmap='gray')
                np.save(f"{self.args.image_folder}/recon/{self.args.group}/{str(idx).zfill(3)}_{epoch}.npy", np.abs(x_sv))

def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
    return a
