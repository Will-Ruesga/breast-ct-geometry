"""
This script performs an experiment of the simulation done based on the nu:view machine from ABCT.
The main difference is that it uses the method K_split to split the data K times,
thus performing K reconstructions.

This is done with the aim to train the Noise2Inverse model.

The pipeline is as follows:
    1. Load the phantom
    2. Generate the projection angles
    3. Compute and save the reconstruction
    4. Split the data K times
    5. Compute the K reconstructions
    6. Save the K reconstructions
"""

import os
import numpy as np

from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from noise import absorption, poisson_noise
from _n2i_context import Simulation, print_boxed


########################################
# Constants
########################################
# Experiment Variables - Define paths for figures, results, and the phantom
PH_PATH  = os.path.abspath("phantoms/file/foam_phantom.npy")
os.makedirs("n2i_experiments/data", exist_ok=True)
OUT_PATH = os.path.abspath("n2i_experiments/data")

# Detector parameters:
PSHAPE  = [256, 512]    # Shape of the detector panel (full panel)
PX_SIZE = 1.0           # Pixel size in arbitrary units

# Geometry and Reconstruction parameters:
DMATRIX      = (1, 5)   # Detector matrix shape (rows, columns)
NPROJ_ANGLES = 800      # Number of projection angles in the geometry
NITER        = 300      # Number of iterations for reconstruction
SX           = 0.0      # Vertical detector separation in pixels
SY           = 0.0      # Horizontal detector separation in pixels
CANGLE       = 0        # Panel curvature in angles

SOD          = 1000     # Source to Object Distance
ODD          = 1500     # Object to Detector Distance
Z_O          = 0        # Start position for vertical movement
Z_F          = 512      # End position for vertical movement
NSPIRALS     = 2        # Number of spirals in the scan trajectory

K            = 4        # Number of splits for the data

ATT          = 200      # Alpha value for the projection = 50% absorption
PHOTON_CT    = 1000     # Photon count for the noise simulation


########################################
# Reconstructions
########################################
def main():
    # Load phantom and downscale
    phantom = np.load(PH_PATH)
    data_range = phantom.max() - phantom.min()

    # Initialize class
    sim = Simulation(p_shape=PSHAPE, 
                     d_matrix=DMATRIX, 
                     px_size=PX_SIZE, 
                     so_dist=SOD, 
                     od_dist=ODD, 
                     z_min=Z_O, 
                     z_max=Z_F, 
                     n_spirals=NSPIRALS, 
                     n_projs=NPROJ_ANGLES, 
                     n_iter=NITER, 
                     d_sep=(SX, SY), 
                     d_curv_angle=CANGLE)
    

    ########################################
    # Reconstruct the phantom
    ########################################
    # Compute vectors and geometry
    vectors = sim.get_vectors()
    vg, pg, projections = sim.geometry(phantom, vectors)

    # Reconstruct and save results
    rec = sim.sirt_rec(vg, pg, projections)
    rec_file = os.path.join(OUT_PATH, f"rec.npy")
    np.save(rec_file, rec)
    print(f"[INFO] Reconstruction saved in dir: {OUT_PATH}")
    
    # Compute metrics
    psnr_rec = peak_signal_noise_ratio(phantom, rec, data_range=data_range)
    ssim_rec = structural_similarity(phantom, rec, data_range=data_range, channel_axis=None)
    

    ########################################
    # Reconstruct + add Noise
    ########################################
    # Create projection angles and add noise
    print(f"Absorption: {absorption(projections)*100:0.0f}%")
    projs_noisy = poisson_noise(projections, photon_count=PHOTON_CT, scale=ATT)
    projs_noisy = projs_noisy.astype(np.float32)

    # Reconstruct and save results
    rec_noisy = sim.sirt_rec(vg, pg, projs_noisy)
    rec_noisy_file = os.path.join(OUT_PATH, f"rec_noisy.npy")
    np.save(rec_noisy_file, rec_noisy)
    print(f"[INFO] Noisy reconstruction saved in dir: {OUT_PATH}")

    # Compute metrics
    psnr_rec_n = peak_signal_noise_ratio(phantom, rec_noisy, data_range=data_range)
    ssim_rec_n = structural_similarity(phantom, rec_noisy, data_range=data_range, channel_axis=None)


    ########################################
    # Reconstruct K-Splits
    ########################################
    # Split data
    K_vectors = sim.K_split(vectors, K, split_vectors=True)  # Split the data into K parts
    K_recs = []
    for k in range(K):
        # Compute geometry and reconstruction for each split
        k_vg, k_pg, k_projections = sim.geometry(phantom, K_vectors[k])

        # Reconstruct split
        k_rec = sim.sirt_rec(k_vg, k_pg, k_projections)
        K_recs.append(k_rec)

    # Save resuslts
    K_recs_file = os.path.join(OUT_PATH, f"K_rec.npy")
    np.save(K_recs_file, K_recs)
    print(f"[INFO] K reconstructions saved in dir: {OUT_PATH}")
    

    ########################################
    # Reconstruct K-Splits + add Noise
    ########################################
    # Split data and add noise
    K_recs_noisy = []
    for k in range(K):
        # Compute geometry and reconstruction for each split
        k_vg, k_pg, k_projections = sim.geometry(phantom, K_vectors[k])
        # Add noise
        k_projs_noisy = poisson_noise(k_projections, photon_count=PHOTON_CT, scale=ATT)
        k_projs_noisy = k_projs_noisy.astype(np.float32)

        # Reconstruct noisy split
        k_rec_n = sim.sirt_rec(k_vg, k_pg, k_projs_noisy)
        K_recs_noisy.append(k_rec_n)

    # Save results
    K_recs_n_file = os.path.join(OUT_PATH, f"K_rec_noisy.npy")
    np.save(K_recs_n_file, K_recs_noisy)
    print(f"[INFO] K noisy reconstructions saved in dir: {OUT_PATH}")


    ########################################
    # Print report
    ########################################
    report_lines = [
        f"Reconstruction Report",
        f"- Rec shape: {rec.shape}",
        f"- Rec noisy shape: {rec_noisy.shape}",
        f"- K Rec shape: {K_recs[0].shape}",
        f"- K Rec noisy shape: {K_recs_noisy[0].shape}",
        f"",
        f"- Metrics:",
        f"    + PSNR Rec: {psnr_rec:.4f} dB",
        f"    + PSNR Rec noisy: {psnr_rec_n:.4f} dB",
        f"    + SSIM Rec: {ssim_rec:.4f}",
        f"    + SSIM Rec noisy: {ssim_rec_n:.4f}",
    ]

    print_boxed(report_lines)
    print(f"\nResults saved in dir: {OUT_PATH}")


########################################
# Main
########################################
if __name__ == "__main__":
    main()