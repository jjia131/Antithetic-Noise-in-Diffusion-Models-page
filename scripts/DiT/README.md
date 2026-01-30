# DiT
**Implementation based on https://github.com/facebookresearch/DiT**

```shell
# Clone the original DiT repository
git clone https://github.com/facebookresearch/DiT.git
cd DiT

# Install DiT dependencies
conda env create -f environment.yml
conda activate DiT

# Replace files with modified versions
# Copy dit_generate.py, qmc_dit_generation.py, dit_analyze.py to the DiT directory
```

**Generate samples with antithetic sampling**
```shell
python dit_generate.py --class-set 1 --batch-size 1 --num-batches 2
```
- --class-set: Class set to generate (1, 2, 3, 4)
- --batch-size: Number of samples per batch
- --num-batches: Number of batches to generate
- --output-dir: Output directory (default: 'output')

**Generate using Quasi-Monte Carlo (Sobol sequences)**
```shell
python qmc_dit_generation.py --class-set 1 --batch-size 8 --num-batches 25
```

**Analyze generated samples**
```shell
python dit_analyze.py --class-set all --metric corr
```
- --class-set: Classes to analyze ('all' or specific class)
- --metric: Analysis metric ('corr', 'ssim', 'lpips')
- --centralized: Use centralized correlation computation