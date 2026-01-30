# DDS

**Implementation based on https://github.com/hyungjin-chung/DDS**
Please follow the original repo to download pre-trained modei weights and sample test data. 

**Image generatin**
Replace `main.py` and `solve_2d.py` and run:
# Generate antithetic samples for MRI reconstruction
```shell
python main.py 60 0 neg 0      # Negative sampling with seed 60
python main.py 60 1 pos 1      # Positive sampling with seed 60
python main.py 80 0 rand1 2    # Random sampling set 1
python main.py 90 0 rand2 3    # Random sampling set 2
```