"""
Script that implements the N2I class used for training and evaluating the Noise2Inverse algorithm.
"""

import os
import torch
import numpy as np

from tqdm import tqdm
from dataclasses import dataclass
from torch.utils.data import DataLoader

from n2i.networks.unet import UNet
from n2i.networks.dncnn import DnCNN
from n2i.n2i_dataset import Noise2InverseDataset


########################################
# Hyperparameters Class
########################################
@dataclass
class Hyperparams:
    """
    Class to store hyperparameters for the N2I model
    Args:
        netname (str): Name of the network to use -> ['unet' | 'dncnn']
        device (str): Device to use for training -> ['cpu' | 'cuda']
        dncnn_layers (int): Number of layers for the DnCNN model
        unet_features (int): Number of features for the UNet model
        epochs (int): Number of epochs
        lr (float): Learning rate
        bs (int): Batch size
        sub_bs (int): Sub-batch divisions for DnCNN
    """
    netname: str = "unet"
    device: str = "cpu"
    dncnn_layers: int = 8
    unet_features: int = 8
    epochs: int = 100
    lr: float = 1e-3
    bs: int = 8
    sub_bs: int | None = None

    # Change device and hyperparameters if CUDA is available
    def __post_init__(self):
        if torch.cuda.is_available():
            self.device = "cuda"
            self.dncnn_layers  = 20
            self.unet_features = 64
            
            self.bs = 8 if self.netname == "dncnn" else 16
            self.sub_bs = 2 if self.netname == "dncnn" else None
            print(f"[INFO] CUDA is available. Updating hyperparameters...")


########################################
# N2I Class
########################################
class N2I:
    def __init__(self, strategy: str = "X:1", K: int = 4, comment: str = "", hyperparams: Hyperparams = None):

        """
        Initialize the Noise2Image denoising model, set up a new run directory, 
        and store all configuration parameters

        Args:
            strategy (str): Strategy of the training dataset -> ['X:1' | '1:X']
            K (int): Number of sub-stacks of projection angles to create. Has to be proportional to the number of projection angles
            comment (str): Optional string to append to the run ID for clarity
            hyperparams (Hyperparams): Network hyperparameters
            evaluate (bool): Avoid creating more workspace when evaluating
        """
        # ==================== Prepare Workspace ==================== #
        # Create runs dir
        runs_dir = os.path.join(os.path.abspath("n2i_experiments"), "runs")
        os.makedirs(runs_dir, exist_ok=True)

        # Determine the current run number
        run_number = sum(os.path.isdir(os.path.join(runs_dir, d)) for d in os.listdir(runs_dir)) + 1

        # Create current run dir & epoch sub-dir
        self.run_id = f"run{run_number}_{comment}" if comment else f"run{run_number}"
        self.run_dir = os.path.join(runs_dir, self.run_id)
        os.makedirs(self.run_dir, exist_ok=True)
        # os.makedirs(os.path.join(self.run_dir, "epochs"), exist_ok=True)
        print(F"[INFO] Creating run: {self.run_id}")

        if hyperparams is None:
            hyperparams = Hyperparams()

        # Check varibles correctness
        assert hyperparams.netname in ["unet", "dncnn"], f"Network '{hyperparams.netname}' not supported. Use ['unet', 'dncnn']"
        assert hyperparams.device in ["cpu", "cuda"], f"Device '{hyperparams.device}' not supported. Use ['cpu', 'cuda']"
        assert strategy in ["X:1", "1:X"], f"Strategy '{strategy}' not supported. Use ['X:1', '1:X']"

        # Store all configuration attributes on the instance
        self.hypms = hyperparams
        self.strategy = strategy
        self.K = K
        self.data_scaling = 200
        print(f"[INFO] N2I Params -> Strategy: {self.strategy} | K: {self.K} | Data scaling: {self.data_scaling}")
        print(f"[INFO] Net Params -> Name: {self.hypms.netname} | Device: {self.hypms.device} | DnCNN layers: {self.hypms.dncnn_layers} | "
              f"UNet feat: {self.hypms.unet_features} | Epochs: {self.hypms.epochs} | LR: {self.hypms.lr} | BS: {self.hypms.bs}\n")


    
    ########################################
    # Training
    #########################################
    def train_net(self, dataloader: DataLoader) -> list[float]:
        """
        Train the noise2image model using the provided reconstruction data
        
        The training process:
        1. For each epoch, trains on each data split
        2. Evaluates model performance at regular intervals
        3. Saves model weights and visualizes results
        
        Args:
            dataloader (DataLoader): DataLoader instance for training the model

        Returns:
            losses (list[float]): List of training losses foe each step
        """
        # Initialize network and optimizer
        net = self._initialize_network()
        optim = torch.optim.Adam(net.parameters(), lr=self.hypms.lr)

        # Compute train_epochs by dividing your desired total epochs by K
        # to obtain the effective number of epochs
        # Because the dataset contains multiple (K) input-target pairs for each slice
        train_epochs = max(self.hypms.epochs // self.K, 1)


        losses = []
        for epoch in range(train_epochs):
            # Train
            ep_loss = []
            print(f"Epoch {epoch + 1}/{train_epochs}")
            for (inp, tgt) in tqdm(dataloader):
                # To device & Data scaling
                input = inp.to(self.hypms.device, non_blocking=True) * self.data_scaling
                target = tgt.to(self.hypms.device, non_blocking=True) * self.data_scaling

                # Compute network output and MSE loss
                output = net(input)
                loss = torch.nn.functional.mse_loss(output, target)
                losses.append(loss.item())
                ep_loss.append(loss.item())

                optim.zero_grad() # Zero the gradients
                loss.backward() # Backpropagation loss
                optim.step() # Update weights
            
            # Save network & Print loss
            print(f"Avg Epoch Loss: {np.array(ep_loss, dtype=np.float32).mean():.4f}")
            # torch.save({"epoch": epoch, "model_state_dict": net.state_dict(), "optim_state_dict": optim.state_dict()},
            #            os.path.join(self.run_dir, f"epochs/w_epoch_{epoch}.torch"))
        # Save final model
        torch.save({"epoch": self.hypms.epochs, "model_state_dict": net.state_dict(), "optim_state_dict": optim.state_dict()},
                   os.path.join(self.run_dir, f"weigths.torch"))
        
        return losses
    

    ########################################
    # Evaluation
    ########################################
    def evaluate(self, dataloader: DataLoader, weigths_path: str) -> np.ndarray:
        """
        Evaluate the trained model on a single reconstruction

        Args:
            dataloader (DataLoader): DataLoader instance for the evaluation dataset
            weigths_path (str): Path to the trained model weights

        Returns:
            n2i_rec_np (np.ndarray): Denoised reconstruction
        """
        # Initialize network and load weights
        net = self._initialize_network()
        state = torch.load(os.path.join(weigths_path, "weigths.torch"))
        net.load_state_dict(state["model_state_dict"])
        net.eval()

        # Evaluate the model on the dataloader
        with torch.no_grad():
            denoised_reconstruction = []
            for (i, batch) in tqdm(enumerate(dataloader)):
                inp, _ = batch

                # To device & Data scaling
                input = inp.to(self.hypms.device) * self.data_scaling

                # Compute network output
                out = net(input)

                # Take mean over batch dimension (splits) & Undo data scaling
                output = out.mean(dim=0) / self.data_scaling

                # Obtain 2D numpy array
                output_np = output.detach().cpu().numpy().squeeze()
                denoised_reconstruction.append(output_np)
                # output_path = os.path.join(output_path, f"output_{i:05d}.tif")
                # tifffile.imwrite(output_path, output_np)
        
        # Save denoised rec as .npy file in the same folder as the model weights
        n2i_rec_np = np.array(denoised_reconstruction)
        np.save(os.path.join(weigths_path, "n2i_rec.npy"), np.array(n2i_rec_np))

        return n2i_rec_np

                
    ########################################
    # Utils
    ########################################
    def _netsettings(self, save: bool = True) -> None | dict:
        """
        Save network configuration parameters to a text file, or return them as a dictionary

        Args:
            save (bool): If True, saves the settings to a $run_dir folder
        """
        # Create a dict with all settings
        settings = {
            "Run ID": self.run_id,
            "Strategy": self.strategy,
            "Num splits": self.K,
            "Network parameters": {
                "Netname": self.hypms.netname,
                "Device": self.hypms.device,
                "UNet features": self.hypms.unet_features,
                "DnCNN layers": self.hypms.dncnn_layers,
                "K-Splits": self.K,
                "Epochs": self.hypms.epochs,
                "Learning rate": self.hypms.lr,
                "Batch size": self.hypms.bs
            }
        }
        if save:
            # Write all settings in one operation with formatted string
            with open(os.path.join(self.run_dir, "settings.txt"), "w") as f:
                f.write(f"--- N2I Parameters ---\n")
                for key, value in settings.items():
                    if isinstance(value, dict):
                        f.write(f"\t- {key} -\n")
                        for sub_key, sub_value in value.items():
                            f.write(f"\t\t{sub_key}: {sub_value}\n")
                    else:
                        f.write(f"\t{key}: {value}\n")
        else:
            return settings

    def _initialize_network(self) -> torch.nn.Module:
        """
        Initialize neural network architecture based on specified type and resolution

        Results:
            network (torch.nn.Module): Initialized neural network instance
        """
        # UNet -> (single input/output channel, base features) | DnCNN -> (single channel, layer depth)
        if self.hypms.netname == "unet":
            network = UNet(1, 1, n_features=self.hypms.unet_features).to(self.hypms.device)
        elif self.hypms.netname == "dncnn":
            network = DnCNN(1, num_of_layers=self.hypms.dncnn_layers).to(self.hypms.device)

        return network
    
    def _initialize_dataloader(self, K_reconstructions: list[np.ndarray], 
                               batch_size: int | None = None, shuffle: bool = True) -> DataLoader:
        """
        Initialize the dataloader for training the models

        Args:
            k_reconstructions (list[np.ndarray]): K reconstructed volumes, shape -> [z, y, x]
            shuffle (bool): Whether to shuffle the dataset each epoch
            num_workers (int): Number of subprocesses for data loading

        Returns:
            DataLoader: DataLoader instance for training
        """
        # Set batch size
        bs = batch_size or self.hypms.bs
        # Build the Dataset
        dataset = Noise2InverseDataset(K_reconstructions, K=self.K, strategy=self.strategy)

        # Wrap in a DataLoader
        dataloader = DataLoader(
            dataset,
            batch_size=bs,
            shuffle=shuffle,
            pin_memory=(self.hypms.device == "cuda"),
        )

        return dataloader
