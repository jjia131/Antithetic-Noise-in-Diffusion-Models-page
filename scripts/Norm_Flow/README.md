# Normalizing Flow
**Implementation based on https://github.com/VincentStimper/normalizing-flows**

```shell
# Clone the normalizing flows repository
git clone https://github.com/VincentStimper/normalizing-flows.git
cd normalizing-flows

# Create conda environment
conda create -n norm_flow
conda activate norm_flow
pip install -r requirements.txt

# Copy norm_flow_generate.py, norm_flow_analyze.py to the repository
```

**Training**
```shell
python norm_flow_train.py
```

**Generate paired samples**
```shell
python norm_flow_generate.py \
    --batch_size 4 \
    --batch_num 25 \
    --device cuda:0
```

**Analyze correlations**

```shell
python norm_flow_analyze.py \
    --base_dir output \
    --batch_num 25 \
    --batch_size 4 \
    --centralized
```
