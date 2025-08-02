import torch
import logging
import numpy as np
from torch.utils.data import Dataset

from models import DiTImputation
from diffusion import create_diffusion

# -------------------------------
# Dataset Classes
# -------------------------------
class TimeSeriesDataset(Dataset):
    """
    Basic PyTorch Dataset for time series data.
    Returns the full observation and positional indices.
    """
    def __init__(self, data):
        if not torch.is_tensor(data):
            data = torch.tensor(data, dtype=torch.float32)
        self.data = data
        self.num_samples = data.shape[0]
        self.N = data.shape[1]  # Length of the time series
        self.K = data.shape[2]  # Number of features

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        sample = self.data[idx]  # (N, K)
        pos = torch.arange(self.N, dtype=torch.float32)  # (N,)
        return sample, pos


class RandomMaskDataset(Dataset):
    """
    Dataset that applies a random mask with a fixed number of missing points to each sample.
    """
    def __init__(self, data, missing_length=8):
        if not torch.is_tensor(data):
            data = torch.tensor(data, dtype=torch.float32)
        self.data = data
        self.missing_length = missing_length
        self.num_samples = data.shape[0]
        self.N = data.shape[1]
        self.K = data.shape[2]

        if missing_length > self.N:
            raise ValueError("missing_length cannot exceed sequence length N.")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        sample = self.data[idx] # (N, K)
        pos = torch.arange(self.N, dtype=torch.float32) # (N,)

        mask = torch.zeros(self.N, dtype=torch.float32) # 0 for observed, 1 for missing
        missing_indices = torch.randperm(self.N)[:self.missing_length]
        mask[missing_indices] = 1.0

        return sample, mask, pos


class FixMaskDataset(Dataset):
    """
    Dataset that applies a pre-defined fixed mask to all samples.
    """
    def __init__(self, data, mask):
        if not torch.is_tensor(data):
            data = torch.tensor(data, dtype=torch.float32)
        if not torch.is_tensor(mask):
            mask = torch.tensor(mask, dtype=torch.float32)

        if mask.shape[0] != data.shape[1]:
            raise ValueError("Mask length must match time series length N.")

        self.data = data
        self.mask = mask # This mask will be used for all samples
        self.num_samples = data.shape[0]
        self.N = data.shape[1]
        self.K = data.shape[2]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        sample = self.data[idx] # (N, K)
        pos = torch.arange(self.N, dtype=torch.float32) # (N,)
        return sample, self.mask.clone(), pos # Return a clone of the mask


class MultiStrategyMaskDataset(Dataset):
    """
    Dataset that generates masks based on a selected strategy,
    combining random and contiguous block masking.
    """
    def __init__(self, data, strategy=1, total_missing=16):
        if not torch.is_tensor(data):
            data = torch.tensor(data, dtype=torch.float32)
        self.data = data
        self.strategy = strategy
        self.total_missing = total_missing
        self.num_samples = data.shape[0]
        self.N = data.shape[1]
        self.K = data.shape[2]

        if strategy not in range(1, 6):
            raise ValueError("Strategy must be an integer between 1 and 5.")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        sample = self.data[idx]  # (N, K)
        pos = torch.arange(self.N, dtype=torch.float32) # (N,)
        mask = self._generate_mask_for_item() # Generate mask for each item
        return sample, mask, pos

    def _generate_mask_for_item(self):
        """Generates a mask according to the selected strategy for a single item."""
        options_map = {
            1: ['random'],
            2: ['random', '2x8'],
            3: ['random', '2x8', '4x4'],
            4: ['random', '2x8', '4x4', '8x2'], # Original had 16x1, changed to 8x2 for consistency if total_missing=16
            5: ['random', '2x8', '4x4', '8x2', '16x1']
        }
        
        current_options = options_map[self.strategy]
        probabilities = [1.0 / len(current_options)] * len(current_options)
        chosen_mask_type = np.random.choice(current_options, p=probabilities)

        if chosen_mask_type == 'random':
            return self._get_random_mask(self.N, self.total_missing)
        
        # For contiguous blocks, parse type like '2x8' -> num_blocks=2, block_length=8
        parts = chosen_mask_type.split('x')
        num_blocks = int(parts[0])
        block_length = int(parts[1])

        if num_blocks * block_length != self.total_missing:
            logging.warning(
                f"Mask type {chosen_mask_type} requires {num_blocks * block_length} missing points, "
                f"but total_missing is {self.total_missing}. Using random mask instead."
            )
            return self._get_random_mask(self.N, self.total_missing)
        
        return self._get_contiguous_mask(self.N, num_blocks, block_length)

    def _get_random_mask(self, N, total_missing):
        """Generates a random mask with `total_missing` points."""
        mask = torch.zeros(N, dtype=torch.float32)
        indices = torch.randperm(N)[:total_missing]
        mask[indices] = 1.0 # 1 indicates missing
        return mask

    def _get_contiguous_mask(self, N, num_blocks, block_length):
        """Generates a mask with non-overlapping contiguous blocks."""
        mask = torch.zeros(N, dtype=torch.float32)
        selected_indices = set()
        max_attempts_per_block = 100 # Safety for finding non-overlapping blocks

        for _ in range(num_blocks):
            attempt = 0
            while attempt < max_attempts_per_block:
                start_index = torch.randint(0, N - block_length + 1, (1,)).item()
                current_block_indices = set(range(start_index, start_index + block_length))

                if not selected_indices.intersection(current_block_indices): # Check for overlap
                    selected_indices.update(current_block_indices)
                    break
                attempt += 1
            else:
                # Fallback if non-overlapping block cannot be found (should be rare with enough space)
                logging.warning("Could not find non-overlapping block, falling back to random for this item.")
                return self._get_random_mask(N, num_blocks * block_length)

        for index in selected_indices:
            mask[index] = 1.0 # 1 indicates missing
        return mask

