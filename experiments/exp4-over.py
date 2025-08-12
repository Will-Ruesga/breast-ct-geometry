"""
Perform experiment 4: Detector overlapping study
"""

import os
import pandas as pd

from tqdm import tqdm
from _context import *
from single_experiment import single_experiment


########################################
# Experiment 4: Overlapping
########################################
# Initialize paths
rec_path = os.path.abspath("experiments/figures/overlap/")
csv_path = os.path.join(os.path.abspath("experiments/results"), f"exp4_over.csv")

# Initialize parameters
projs_values = [200, 400, 600, 800]
iters_values = [50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
d_matrix = (1, 5)
seps_x = [-0.8, -10.0]
curv = 0.0

# Save values for reconstruction results
save_vals = {200}

# Loop through pairs and run experiments
results = []
total_runs = len(seps_x) * len(projs_values) * len(iters_values)
for n_projs, n_iter, sep_x in tqdm(
    product(projs_values, iters_values, seps_x),
    total=total_runs, desc="Exp4 over", unit="run"):
    psnr, ssim, _, rec = single_experiment(
        dr=d_matrix[0],
        dc=d_matrix[1],
        n_projs=n_projs,
        n_iter=n_iter,
        sep_x=sep_x,
        sep_y=0.0,
        curv_angle=curv,
    )
    results.append({
        "projs": n_projs,
        "iter":  n_iter,
        "sep_x": sep_x,
        "psnr":  psnr,
        "ssim":  ssim,
    })

    # Save the reconstruction result as a .npy file
    if (n_projs in save_vals) and \
       (n_iter in save_vals) and n_projs == n_iter:
        rec_path_full = os.path.join(rec_path, f"rec_p{n_projs}_i{n_iter}_dm1x5_sx{sep_x}_sy0_c0.npy")
        np.save(rec_path_full, rec)


# Convert results to DataFrame
df_res = pd.DataFrame(results)

# Group by (projs, iter) and compute mean & std
df_avg = (df_res.groupby(["projs", "iter", "sep_x"])
          .agg(psnr_avg = ("psnr", "mean"),
               psnr_std = ("psnr", "std"),
               ssim_avg = ("ssim", "mean"),
               ssim_std = ("ssim", "std"),
               ).reset_index())

# Save the results to a CSV file
df_avg.to_csv(csv_path, index=False)