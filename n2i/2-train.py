"""
Script to train the Noise2Inverse model using the reconstructed data given by the 
`1-reconstruction.py` script.

The pipeline is as follows:
    1. Load the K reconstructions
    2. Train the N2I model
    3. Save the model and loss for further evaluation
"""

import os
import argparse
import numpy as np

from _n2i_context import N2I, Hyperparams, print_boxed


########################################
# Constants
########################################
# # Experiment Variables - Define paths for figures, results, and the phantom
IN_PATH = os.path.abspath("n2i_experiments/data")


########################################
# Train & Evaluate the model
########################################
def main(hyp: Hyperparams, strategy: str = "X:1", K_splits: int = 4):
    # Initialize the N2I class
    n2i = N2I(strategy=strategy, K=K_splits, hyperparams=hyp)

    # Load the K reconstructions
    rec = np.load(os.path.join(IN_PATH, "rec_noisy.npy"))
    K_rec = np.load(os.path.join(IN_PATH, "K_rec_noisy.npy"))

    # Initialize class & Create Dataloader
    dataloader_train = n2i._initialize_dataloader(K_rec, shuffle=True)

    # Train the model
    loss = n2i.train_net(dataloader_train)
    loss_np = np.array(loss, dtype=np.float32)
    print(f"[INFO] Training comepleted")

    # Save the loss for evaluation in the /runs/$run_id folder
    np.save(os.path.join(n2i.run_dir, "loss.npy"), loss_np)

    # Save nerwork settings in the /runs/$run_id folder
    n2i._netsettings()
    print(f"[INFO] Network settings & Loss saved")

    # Create evaluation Dataloader & evaluate the model
    
    dataloader_eval = n2i._initialize_dataloader(K_rec, batch_size=n2i.K, shuffle=False)
    n2i_rec = n2i.evaluate(dataloader_eval, n2i.run_dir)
    print(f"[INFO] Evaluation completed")

    # Print the training and evaluation report
    report_lines_train = [
        f"Training Report",
        f"- Run ID: {n2i.run_id}",
        f"- Strategy: {n2i.strategy}",
        f"- K: {n2i.K}",
        f"- Network: {n2i.hypms.netname}",
        f"- Epoch: {n2i.hypms.epochs}",
        f"- Learning Rate: {n2i.hypms.lr}",
        f"- Batch Size: {n2i.hypms.bs}",
    ]
    report_lines_eval = [
        f"Evaluation Report",
        f"- Run ID: {n2i.run_id}",
        f"- Loss -> Mean: {loss_np.mean():.2f}, Last: {loss_np[-1]:.2f}",
        f"- Rec Shape: {rec.shape}",
        f"- N2I Rec Shape: {n2i_rec.shape}",
    ]

    print_boxed(report_lines_train)
    print("")
    print_boxed(report_lines_eval)
    print(f"\nTraining loss & Denoised reconstruction saved in folder: {n2i.run_dir}")


########################################
# Main
########################################
if __name__ == "__main__":
    K = 4
    strategy = "X:1"
    hyp = Hyperparams(netname="dncnn",
                        device="cuda",
                        dncnn_layers=20,
                        unet_features=0,
                        epochs=100,
                        lr=0.01,
                        bs=8,
                        sub_bs=None)

    # Experiment loop for average loss
    experiments = np.arange(1, 21, 1)

    for _ in experiments:
        main(hyp=hyp, strategy=strategy, K_splits=K)