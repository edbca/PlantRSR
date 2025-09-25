# PlantRSR

This repository contains the implementation of the following paper:
PlantRSR: A New Plant Dataset and Method for Reference-based Super-Resolution

## Overview


## Dependencies and Installation

- Python >= 3.8
- CUDA 12.1
- PyTorch >= 2.2.1
- mamba-ssm >= 2.1.0
- MinkowskiEngine >= 0.5.4


## Get Started

### PlantRSR Dataset

<div align=center>
<img src='./figs/PlantRSR_testing1.png' width=2530>
    <img src='./figs/PlantRSR_testing2.png' width=2530>
    <img src='./figs/PlantRSR_testing3.png' width=2530>
    <img src='./figs/PlantRSR_testing4.png' width=2530>
    <img src='./figs/PlantRSR_testing5.png' width=2530>
</div>

### Test

We provide quick test code with the pretrained model.

1. Modify the paths to dataset and pretrained model in the following yaml files for configuration.

    ```bash
    ./options/test/test_PlantRSR_mse.yml
    ```

2. Run test code for models trained using only **reconstruction loss**.

    ```bash
    python mmsr/test.py -opt "options/test/test_PlantRSR_mse.yml"
    ```

   Check out the results in in `./results`


### Train

All logging files in the training process, *e.g.*, log message, checkpoints, and snapshots, will be saved to `./experiments` and `./tb_logger` directory.

1. Modify the paths to dataset in the following yaml files for configuration.
    ```bash
    ./options/train/stage3_restoration_mse.yml
    ```
2. Train restoration network.
   ```bash
   # prepare the dataset path and pretrained model path in the following yaml
   
   python mmsr/train.py -opt "options/train/stage3_restoration_mse.yml"
   ```
