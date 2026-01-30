### DPS
**Implementation based on https://github.com/DPS2022/diffusion-posterior-sampling**
Clone the official DPS repo, and use scripts under `DPS`. 
Replace dataloader in `data` and use `generate_DPS.python` to generate images using negated initial noise. 

```shell
python3 generate_DPS.py --model_config=configs/model_config.yaml --diffusion_config=configs/diffusion_config.yaml --task_config=configs/inpainting_config.yaml --gpu 0 --seed 79 --name pos

python3 generate_DPS.py --model_config=configs/model_config.yaml --diffusion_config=configs/diffusion_config.yaml --task_config=configs/inpainting_config.yaml --gpu 0 --seed 79 --name neg

python3 generate_DPS.py --model_config=configs/model_config.yaml --diffusion_config=configs/diffusion_config.yaml --task_config=configs/inpainting_config.yaml --gpu 0 --seed 80 --name rand1

python3 generate_DPS.py --model_config=configs/model_config.yaml --diffusion_config=configs/diffusion_config.yaml --task_config=configs/inpainting_config.yaml --gpu 0 --seed 81 --name rand2
```

In `diffusion_config.yaml`, change 
```shell
sampler: ddim
timestep_respacing: ddim20
```

Then, for PSNR and L1 uncertainty quantification, use `DPS_metric.ipynb`.