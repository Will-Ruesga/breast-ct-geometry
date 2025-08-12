"""
Perform experiment 2: Computational time analysis
"""

import os
import pandas as pd

from tqdm import tqdm
from _context import *
from single_experiment import single_experiment


########################################
# Experiment 2: Computational Time
########################################
# Initialize path
csv_path = os.path.join(os.path.abspath("experiments/results"), f"exp2_comptime.csv")

# Initialize parameters
n_projs = 100
n_iter = 1
sep_x = 0.0
sep_y = 0.0
curv = 0.0

# Set unique detector pairs
seen = set()
unique_pairs = []
for rows in range(1, 4+1):
    for cols in range(1, 11+1):
        det_count = rows * cols
        if det_count not in seen:
            seen.add(det_count)
            unique_pairs.append((rows, cols))

# Execute the experiments
results = []
experiments = 40
total_runs = experiments * len(unique_pairs)
for _, (dr, dc) in tqdm(
    product(range(experiments), unique_pairs),
    total=total_runs,
    desc="Exp2 comptime",
    unit="run"
):
    psnr, ssim, rec_time, _ = single_experiment(
        dr=dr, dc=dc,
        n_projs=n_projs,
        n_iter=n_iter,
        sep_x=sep_x,
        sep_y=sep_y,
        curv_angle=curv,
    )

    results.append({
        "dr":        dr,
        "dc":        dc,
        "rec_time":  rec_time,
        "psnr":      psnr,
        "ssim":      ssim,
    })

# Convert results to DataFrame
df_res = pd.DataFrame(results)

# Group by (projs, iter) and compute mean & std
df_avg = (df_res.groupby(["dr", "dc"])
          .agg(rec_time_avg = ("rec_time", "mean"),
               rec_time_std = ("rec_time", "std"),
               psnr_avg = ("psnr", "mean"),
               psnr_std = ("psnr", "std"),
               ssim_avg = ("ssim", "mean"),
               ssim_std = ("ssim", "std"),
               ).reset_index())

# Save the results to a CSV file
df_avg.to_csv(csv_path, index=False)