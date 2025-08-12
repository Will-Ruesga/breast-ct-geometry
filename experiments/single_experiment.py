"""
This script contains a callable funtion that performs a single experiment of
the simulation done based on the nu:view machine from ABCT. In this
simulation the following parameters can be modified:

- Phantom used
- Number of detector rows and columns
- Number of projections used in reconstruction
- Number of iterations of the reconstruction algorithm
- Detector separation in x,y dimensions
- Panel curvature angle

The simulation pipeline:
    1. Loads a foam phantom for scanning
    2. Initializes the simulation class with the selected parameters
    3. Performs a the projections following the desired geometry 
    4. Reconstructs the 3D volume using SIRT
    5. Evaluates reconstruction quality using PSNR and SSI metrics
    6. Optionally plots the results
    7. Returns the PSNR and SSIM values

"""

import os
import time
import numpy as np

from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from _context import *


########################################
# Constants
########################################
# Experiment Variables - Define paths for figures, results, and the phantom
PH_PATH = os.path.abspath("phantoms/file/foam_phantom.npy")

# Detector parameters:
PSHAPE = [256, 512]  # Shape of the detector panel (full panel)
PX_SIZE = 1.0        # Pixel size in arbitrary units

# Geometry and Reconstruction parameters:
SOD = 1000          # Source to Object Distance
ODD = 1500          # Object to Detector Distance
Z_O = 0             # Start position for vertical movement
Z_F = 512           # End position for vertical movement
NSPIRALS = 2        # Number of spirals in the scan trajectory


########################################
# Single Experiment Simulation
########################################
def single_experiment(dr: int = 1, dc: int = 2,
                      n_projs: int = 100, n_iter: int = 20,
                      sep_x: float = 0.0, sep_y: float = 0.0,
                      curv_angle: float = 0.0,
                      plots: str = "0"):
    """"
    Main function to run the single experiment simulation

    Args:
        dr (int): Number of detector rows
        dc (int): Number of detector columns
        n_projs (int): Number of projections to use in reconstruction
        n_iter (int): Number of iterations for the reconstruction algorithm
        sep_x (float): Separation in the x direction (horizontal separation)
        sep_y (float): Separation in the y direction (vertical separation)
        curv_angle (float): Panel curvature angle in degrees
        plots (str): Whether to plot results or not ("1" for yes, "0" for no)
    
    Returns:
        psnr_value (float): Peak Signal-to-Noise Ratio
        ssim_value (float): Structural Similarity Index
    """
    
    d_matrix = (dr, dc)
    # Load phantom and downscale
    phantom = np.load(PH_PATH)

    # Initialize class
    sim = Simulation(p_shape=PSHAPE, 
                     d_matrix=d_matrix, 
                     px_size=PX_SIZE, 
                     so_dist=SOD, 
                     od_dist=ODD, 
                     z_min=Z_O, 
                     z_max=Z_F, 
                     n_spirals=NSPIRALS, 
                     n_projs=n_projs, 
                     n_iter=n_iter, 
                     d_sep=(sep_x, sep_y), 
                     d_curv_angle=curv_angle,
                     warning=False,)
    
    # Compute geometry and reconstruction
    vectors = sim.get_vectors()
    vg, pg, projections = sim.geometry(phantom, vectors)

    # Perform reconstruction using either FBP or SIRT
    start = time.time()
    reconstruction = sim.sirt_rec(vg, pg, projections)
    end = time.time()
    rec_time = end - start

    # Compute Metrics: PSNR and SSIM
    data_range = phantom.max() - phantom.min()
    psnr_value = peak_signal_noise_ratio(phantom, reconstruction, data_range=data_range)
    ssim_value = structural_similarity(reconstruction, phantom, data_range=data_range)

    # Create visualization
    if plots == "1":
        title = f"Foam Phantom Reconstruction - Projs: {n_projs}, Iter: {n_iter}, Sep: ({sep_x},{sep_y}), Angle: {curv_angle}"
        plot_panel_distribution(vectors, n_projs, sim.p_shape, sim.d_shape, fig_name=title)
        vol_names = ["Phantom", "Projections", "Reconstruction"]
        plot3d_2sync_3vol(phantom, projections, reconstruction, vol_names=vol_names, fig_name=title)
    
    return psnr_value, ssim_value, rec_time, reconstruction
