## Environment Setup
For all experiments, we use `python==3.10.17`, and all dependencies are listed in [requirements.txt](requirements.txt). 

To install dependencies, use `pip install -r requirements.txt`

**Please refer to the `README.md` file in each application’s folder. The following instructions apply only to self-implemented code.**


## Correlation and Diversity Experiment (CIFAR10, Church, CelebA) 

### Available Metrics
| Metric       | Description                               |
| ------------ | ----------------------------------------- |
| `coor`       | Pearson correlation                       |
| `lpips`      | Learned Perceptual Image Patch Similarity |
| `ssim`       | Structural Similarity Index               |


### Image Generation (CIFAR10 as example)

```shell
python generate.py --seed 37 --group pos --model cifar10 --epochs 20 --batch_size 80
python generate.py --seed 37 --group neg --model cifar10 --epochs 20 --batch_size 80
python generate.py --seed 38 --group rand --model cifar10 --epochs 20 --batch_size 80
python generate.py --seed 39 --group rand --model cifar10 --epochs 20 --batch_size 80
```
Images will be saved in: default path `../output/DDIM/<model>/<group>(seed=<seed>)/`

### Evaluation

```shell
python metric/diversity.py --dataset cifar10 --seed 37 --metric corr
```
Output will be 
- Summary statistics (mean, min, max, percentiles) for:
  - POS vs NEG image similarities
  - RAND vs RAND image similarities
- Average relative improvement, representing how much more/less similar the pos-neg group is compared to baseline rand-rand.


## Uncertainy Quantification

### Available Metrics
| Metric       | Description                               |
| ------------ | ----------------------------------------- |
| `mean`       | Raw mean pixel intensity                  |
| `brightness` | Grayscale perceptual brightness           |
| `contrast`   | Vertical contrast (top vs. bottom halves) |
| `centroid`   | Vertical pixel intensity centroid         |

### CIFAR10 as exmaple
Again, use **CIFAR10** as example, and assume images are already generated using commands above. Use the following command to compute confidence intervals:
```shell
python metric/uncertainty.py --dataset cifar10 --seed 37 --metric mean
```

### QMC 
To generate images using QMC (Sobol-sequence) noise,
```shell
python generate_qmc.py --seed 42
```
Once QMC images are generated, evaluate statistical uncertainty,
```shell
python metric/qmc_uncertainty.py --seed 42 --metric contrast
```

## Detailed Usage
### DDPM Generation
```shell
python generate.py \
  --out_dir <path-for-images> \
  --epochs 16 \
  --batch_size 64 \
  --device cuda \
  --steps 1000 \
  --method DDPM \
  --model cifar10 \
  --group pos \
  --seed 37
```
This will generate `16*64` images under `<path-for-images>/DDPM/cifar10/pos(seed=37)` directory.

### DDIM Generation
```shell
python generate.py \
  --out_dir <path-for-images> \
  --epochs 16 \
  --batch_size 32 \
  --device cuda \
  --steps 1000 \
  --method DDIM \
  --inference_steps 20 \
  --model cifar10 \
  --group pos \
  --seed 37
```
This will generate `16*32` images under `<path-for-images>/DDIM/cifar10/pos(seed=37)` directory.

### Stable Diffusion Generation
For single prompt,
```shell
python generate_StableDiffusion.py \
  --prompt "A cat on grass" \
  --out_dir <path-for-images> \
  --epochs 10 \
  --batch_size 20 \
  --device cuda \
  --steps 1000 \
  --inference_steps 20 \
  --group pos \
  --seed 37
```
This will generate `10*20` images under `<path-for-images>/StableDiffusion/<first-30-prompt-chars>/pos(seed=<random-seed>)` directory.

For multiple prompts in the file,
```shell
python generate_StableDiffusion.py \
  --prompt_file prompts.txt \
  --prompt_size 100 \
  --out_dir <path-for-images> \
  --epochs 2 \
  --batch_size 50 \
  --device cuda \
  --steps 1000 \
  --inference_steps 20 \
  --group pos \
  --seed 37 \
  --rseed 37 \
  --silence
```
This will generate `2*50` images under `<path-for-images>/StableDiffusion/<first-30-prompt-chars>/pos(seed=<random-seed>)` directory for each prompt in [prompts.txt](prompts.txt) with at most `--prompt_size` prompts selected.