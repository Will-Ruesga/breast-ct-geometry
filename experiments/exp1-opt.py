"""
Perform experiment 1: Optimization of the reconstruction algrothm
"""

import os
import pandas as pd

from tqdm import tqdm
from _context import *
from single_experiment import single_experiment


########################################
# Experiment 1: Optimization
########################################
# Initialize path
csv_path = os.path.join(os.path.abspath("experiments/results"), f"exp1_opt.csv")

# Initialize parameters
projs_values = [200, 400, 600, 800, 1000]
iters_values = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
d_matrix = (1, 1)
sep_x = 0.0
sep_y = 0.0
curv = 0.0

# Execute the experiments
results = []
experiments = 1
total_runs = experiments * len(projs_values) * len(iters_values)
for n_exp, n_projs, n_iter in tqdm(
    product(range(experiments), projs_values, iters_values),
    total=total_runs,
    desc="Exp1 opt",
    unit="run"
):
    psnr, ssim, _, _ = single_experiment(
        dr=d_matrix[0],
        dc=d_matrix[1],
        n_projs=n_projs,
        n_iter=n_iter,
        sep_x=sep_x,
        sep_y=sep_y,
        curv_angle=curv,
    )

    results.append({
        "projs": n_projs,
        "iter":  n_iter,
        "psnr":  psnr,
        "ssim":  ssim,
    })

# Convert results to DataFrame
df_res = pd.DataFrame(results)

# Group by (projs, iter) and compute mean & std
df_avg = (df_res.groupby(["projs", "iter"])
          .agg(psnr_avg = ("psnr", "mean"),
               psnr_std = ("psnr", "std"),
               ssim_avg = ("ssim", "mean"),
               ssim_std = ("ssim", "std"),
               ).reset_index())

# Save the results to a CSV file
df_avg.to_csv(csv_path, index=False)