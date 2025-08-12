"""
Perform experiment 5: Detector curvature
"""

import os
import pandas as pd

from tqdm import tqdm
from _context import *
from single_experiment import single_experiment


########################################
# Experiment 5: Curvature
########################################
# Initialize paths
rec_path = os.path.abspath("experiments/figures/curvature/")
csv_path = os.path.join(os.path.abspath("experiments/results"), f"exp5_curv.csv")

# Initialize parameters
n_projs = 800
n_iter = 300
d_matrix = (1, 4)
sep_x = 0.0
sep_y = 0.0
curvs = np.arange(0.0, 46.0, 1.0)

# Values to save reconstruction results
save_vals = {0.0, 5.0, 10.0, 20.0, 30.0, 45.0}

# Loop through pairs and run experiments
results = []
for curv in tqdm(curvs, total=len(curvs), desc="Exp5 curv", unit="run"):
    psnr, ssim, _, rec = single_experiment(
        dr=d_matrix[0],
        dc=d_matrix[1],
        n_projs=n_projs,
        n_iter=n_iter,
        sep_x=sep_x,
        sep_y=sep_y,
        curv_angle=curv,
    )
    results.append({
        "curv":  curv,
        "psnr":  psnr,
        "ssim":  ssim,
    })

    # Save the reconstruction result as a .npy file
    if (curv in save_vals):
        rec_path_full = os.path.join(rec_path, f"rec_p{n_projs}_i{n_iter}_dm1x5_sx0_sy0_c{curv}.npy")
        np.save(rec_path_full, rec)


# Convert results to DataFrame
df_res = pd.DataFrame(results)

# Group by (projs, iter) and compute mean & std
df_avg = (df_res.groupby(["curv"])
          .agg(psnr_avg = ("psnr", "mean"),
               psnr_std = ("psnr", "std"),
               ssim_avg = ("ssim", "mean"),
               ssim_std = ("ssim", "std"),
               ).reset_index())

# Save the results to a CSV file
df_avg.to_csv(csv_path, index=False)