"""
This script implements the Noise2InverseDataset class, which uses the torch.utils.data.Dataset class to create
a Dataloader for the Noise2Inverse (N2I) model.
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from itertools import combinations

class Noise2InverseDataset(Dataset):
    def __init__(self,
                 dataset: list[np.ndarray],
                 strategy: str = "X:1",
                 K: int = 4):
        """
        Initialize the input and target indexes based on the strategy and K

        Args:
            dataset ([np.ndarray]): Input of K reconstructions -> K*[z, y, x]
            strategy (str): 'X:1' or '1:X'
            K (int): number of splits
        """
        # Assert that each split has the correct shape
        assert len(dataset) == K, f"Number of datasets must be {K}"
        assert dataset[0].ndim == 3, "Each dataset must be a 3D numpy array"
        assert all([d.shape == dataset[0].shape for d in dataset]), "All datasets must have the same shape"

        # Assert strategy is valid
        assert strategy in ["X:1", "1:X"]
        self.dataset = dataset
        self.strategy = strategy
        self.K = K

        # Set the number of input images depending on the strategy
        n_inputs = (self.num_splits - 1) if self.strategy == "X:1" else 1

        # For K=4, 1:X, we have
        # input_indexes  = [(0,),      (1,),      (2,),      (3,)]
        # target_indexes = [{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}]
        indexes = set(range(self.num_splits))
        self.input_indexes = list(combinations(indexes, n_inputs))
        self.target_indexes = [indexes - set(idxs) for idxs in self.input_indexes]
    
    @property
    def num_splits(self) -> int:
        return len(self.dataset)

    @property
    def num_slices(self) -> int:
        return len(self.dataset[0])

    def __getitem__(self, index) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Given an index, return the input and target stacks for training

        Args:
            index (int): Index of the training pair to retrieve,
                         the index references the full reconstruction,
                         not the splited ones
        """
        # Get the number of splits as K
        K = self.num_splits

        # Compute slice index in the k reconstruction
        slice_index = index // K

        # Compute the type of split for that index
        split_index = index % K
        
        # Select the type of input/target split for the current index
        rel_input_indexes = self.input_indexes[split_index]
        rel_target_indexes = self.target_indexes[split_index]

        # Get the K slices from the dataset selected by the index
        slices = [self.dataset[i][slice_index] for i in range(K)]

        # Get input/target slices based on the selected split
        input_stacks_np = [slices[j] for j in rel_input_indexes]
        target_stacks_np = [slices[j] for j in rel_target_indexes]

        # Convert the input/target stacks to torch tensors
        input_stacks = [torch.from_numpy(stack).to(torch.float32) for stack in input_stacks_np]
        target_stacks = [torch.from_numpy(stack).to(torch.float32) for stack in target_stacks_np]

        # Compute mean for training
        input_image = torch.mean(torch.stack(input_stacks), dim=0).unsqueeze(0)   # → [1, y, x] | [1, H, W]
        target_image = torch.mean(torch.stack(target_stacks), dim=0).unsqueeze(0)   # → [1,y, x] | [1, H, W]

        return input_image, target_image
    
    def __len__(self) -> int:
        return self.num_splits * self.num_slices