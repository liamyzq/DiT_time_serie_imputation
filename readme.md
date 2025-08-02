# Time Series Imputation using DiT

This project adapts the DiT (Diffusion Transformer) codebase from [facebookresearch/DiT](https://github.com/facebookresearch/DiT) for the task of time series imputation, specifically handling block missing data.

## Files

-   `model.py`: Contains the modified DiT model adapted for time series imputation. This file is based on the original `model.py` from the DiT repository.
-   `training_masks.py`: Implements different types of mixed mask training strategies used for the imputation task.
-   `data_generation.ipynb`: Notebook used for generating synthetic time series data, including Gaussian and Latent Gaussian Processes.