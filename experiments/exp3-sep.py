"""
Perform experiment 3: Detector separation
"""

import os
import pandas as pd

from tqdm import tqdm
from _context import *
from single_experiment import single_experiment


########################################
# Experiment 3: Separation
########################################
# Initialize paths
rec_path = os.path.abspath("experiments/figures/separation/")
csv_path = os.path.join(os.path.abspath("experiments/results"), f"exp3_sep.csv")

# Initialize parameters
n_projs = 800
n_iter = 300
d_matrix = (3, 5)
seps_x, seps_y = [-10.0, -9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1,
                  0.0, 0.1, 0.2 , 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 2.0 , 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
curv = 0.0

# Build a flat list of (sep_x, sep_y) pairs
pairs = [(x, 0.0) for x in seps_x] + [(0.0, y) for y in seps_y]

# Values to save reconstruction results
save_vals = {10.0, 0.8, 0.4}

# Loop through pairs and run experiments
results = []
for sep_x, sep_y in tqdm(pairs, total=len(pairs), desc="Exp3 sep", unit="run"):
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
        "sep_x": sep_x,
        "sep_y": sep_y,
        "psnr":  psnr,
        "ssim":  ssim,
    })

    # Save the reconstruction result as a .npy file
    if (sep_y == 0.0 and abs(sep_x) in save_vals) or \
       (sep_x == 0.0 and abs(sep_y) in save_vals):
        rec_path_full = os.path.join(rec_path, f"rec_p{n_projs}_i{n_iter}_dm3x3_sx{sep_x}_sy{sep_y}_c0.npy")
        np.save(rec_path_full, rec)


# Convert results to DataFrame
df_res = pd.DataFrame(results)

# Group by (projs, iter) and compute mean & std
df_avg = (df_res.groupby(["sep_x", "sep_y"])
          .agg(psnr_avg = ("psnr", "mean"),
               psnr_std = ("psnr", "std"),
               ssim_avg = ("ssim", "mean"),
               ssim_std = ("ssim", "std"),
               ).reset_index())

# Save the results to a CSV file
df_avg.to_csv(csv_path, index=False)