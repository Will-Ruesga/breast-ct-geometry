"""
This script is used to visualize the results of the Noise2Inverse (N2I) reconstruction
Metrcis are calculated using the skimage library.

The pipeline is as follows:
    1. Load the phantom, reconstruction, denoised reconstruction and training loss
    2. Plot the phantom, reconstruction and N2I reconstruction
    3. Calculate the PSNR and SSIM metrics
    4. Plot the loss
"""
import os
import argparse
import numpy as np

from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from _n2i_context import plot3d_3sync_vol, plot_loss, print_boxed, parse_settings


########################################
# Constants
########################################
# Get run from argparse
parser = argparse.ArgumentParser(description="Evaluate N2I reconstruction")
parser.add_argument("-r","--run_id", type=str, default="run1",
                    help="Run ID for the experiment (default: run1)")
args = parser.parse_args()
run_id = args.run_id

# Paths
ph_path       = os.path.abspath("phantoms/file/foam_phantom.npy")
rec_path      = os.path.abspath("n2i_experiments/data/rec_noisy.npy")
n2i_path      = os.path.abspath(f"n2i_experiments/runs/{run_id}/n2i_rec.npy")
loss_path     = os.path.abspath(f"n2i_experiments/runs/{run_id}/loss.npy")
settings_path = os.path.abspath(f"n2i_experiments/runs/{run_id}/settings.txt")


########################################
# Compute metrics
########################################
# Read device from settings.txt
params = parse_settings(settings_path)

# Check device
device = params["Device"]
if device is None:
    raise RuntimeError(f"Couldn't find 'Device:' in {settings_path}")

# Load phantom and (maybe) down‐scale
phantom = np.load(ph_path)
phantom = phantom[80:220, :, :] # To match the size of the reconstructions

# Load reconstructions
data_scaling = 200
rec_noisy = np.load(rec_path)
n2i_rec = np.load(n2i_path)

# Load loss
loss = np.load(loss_path)

# Compute PSNR
data_range = phantom.max() - phantom.min()
psnr_ph_vs_noisy = peak_signal_noise_ratio(phantom, rec_noisy, data_range=data_range)
psnr_ph_vs_n2i = peak_signal_noise_ratio(phantom, n2i_rec, data_range=data_range)

# Compute SSIM
ssim_ph_vs_noisy = structural_similarity(phantom, rec_noisy, data_range=data_range, channel_axis=None)
ssim_ph_vs_n2i = structural_similarity(phantom, n2i_rec, data_range=data_range, channel_axis=None)

# Print metrics
report_lines = [
    f"Report for Run: {run_id}",
    f"",
    f"Parameters:",
    f"- Netname: {params['Netname']}, Strategy: {params['Strategy']}",
    f"- Epochs: {params['Epochs']}, Learning rate: {params['Learning rate']}",
    f"",
    f"Metrics:",
    f"- Phantom VS Rec Noisy -> PSNR: {psnr_ph_vs_noisy:.4f} dB, SSIM: {ssim_ph_vs_noisy:.4f}",
    f"- Phantom VS N2I -> PSNR: {psnr_ph_vs_n2i:.4f} dB, SSIM: {ssim_ph_vs_n2i:.4f}",
    ]
print_boxed(report_lines)


########################################
# Plot the volumes
########################################
# Volume names for plotting
names = ["Phantom", "Reconstruction", "N2I Reconstruction"]
title = f"Noise2Inverse Reconstruction Comparison"

# Plot the training loss
title = f"Training Loss for {run_id}"
plot_loss(loss, fig_name=title)

# Plot the volumes
plot3d_3sync_vol(phantom, rec_noisy, n2i_rec, vol_names=names, fig_name=title)
