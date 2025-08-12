# Breast CT Geometry Simulation and Noise2Inverse Reconstruction

This repository contains the implementation for breast CT geometry simulation and reconstruction experiments using the AB-CT **nu:view** machine simulation with ASTRA Toolbox and Noise2Inverse (N2I) deep learning algorithms.

---

## Project Introduction

This project is part of a thesis investigating breast CT geometry optimization through:

- **CT Simulation**: Simulating the AB-CT nu:view machine using ASTRA Toolbox  
- **Phantom Generation**: Creating calibration and foam phantoms for testing  
- **Noise2Inverse (N2I)**: Deep learning reconstruction from noisy projections  
- **Geometry Optimization**: Systematic experiments on detector configurations  

---

## Detailed Project Structure

```plaintext
├── experiments/              # Systematic geometry experiments
│   ├── exp1-opt.py           # Optimization experiments (projections/iterations)
│   ├── exp2-time.py          # Timing performance experiments
│   ├── exp3-sep.py           # Detector separation experiments
│   ├── exp4-over.py          # Detector overlap experiments
│   ├── exp5-curv.py          # Detector curvature experiments
│   └── single_experiment.py  # Individual experiment runner
│
├── n2i/                      # Noise2Inverse implementation
│   ├── data/                 # Training and phantom data
│   ├── results/              # Experiment results
│   │── runs/                 # Training logs and models
│   ├── 1-reconstruction.py   # CT reconstruction pipeline
│   ├── 2-train.py            # N2I model training
│   ├── 3-metrics.py          # Evaluation metrics
│   └── noise.py              # Noise modeling functions
│
├── phantoms/                 # Phantom generation
│   ├── calibration_phantom.py # Simple geometric phantom
│   └── foam_phantom.py       # Complex foam-like phantom
|
├── src/                      # Source code
│   ├── n2i/                      # N2I core
│   │   ├── n2i_dataset.py        # PyTorch dataset implementation
│   │   ├── n2i.py                # Main N2I class
│   │   └── networks/             # Neural network architectures
│   │       ├── unet.py           # U-Net implementation
│   │       └── dncnn.py          # DnCNN implementation
│   ├── simulation/               # CT simulation core
│   │   └── simulation.py         # ASTRA-based CT simulator
│   └── utils/                    # Utility functions
│       └── utils.py              # Visualization and helper functions
```

---

## Technical Features

### CT Simulation
- **Multi-detector support**: Configurable detector arrays (rows × columns)  
- **Spiral scanning**: Configurable trajectories with multiple rotations  
- **Flexible geometry**: Adjustable distances and angles  
- **Detector options**: Support for separation and curvature  
- **SIRT reconstruction**: Iterative reconstruction using ASTRA Toolbox  

### Noise2Inverse (N2I)
- **Self-supervised**: Training without clean ground truth  
- **Architectures**: U-Net and DnCNN supported  
- **K-fold strategy**: Subset training for robustness  
- **CUDA**: GPU acceleration for training and inference  

### Experimental Framework
- **Systematic optimization**: Grid search across geometry parameters  
- **Evaluation metrics**: PSNR and SSIM  
- **Hardware performance**: Timing and memory benchmarks  
- **Custom phantoms**: For simulation diversity  

---

## Installation Guide

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended for ASTRA and PyTorch)


### Dependencies

```bash
pip install -r requirements.txt
```

### ASTRA Toolbox Installation

Install ASTRA via **conda** for compatibility:

```bash
conda install -c astra-toolbox astra-toolbox
```

---

## Usage Instructions

### 1. Generate Phantoms

```bash
python phantoms/calibration_phantom.py
python phantoms/foam_phantom.py
```

### 2. Run CT Reconstruction

```bash
python n2i/1-reconstruction.py
```

### 3. Train N2I Model

```bash
python n2i/2-train.py
```

### 4. Evaluate Results

```bash
python n2i/3-metrics.py
```

### 5. Run Geometry Experiments

```bash
python experiments/exp1-opt.py  # Or any other experiment script
```

---

## Technical Documentation

### Key Classes

#### `simulation.py`
- Configurable geometry  
- Supports multi-detector spiral scanning  
- SIRT reconstruction using ASTRA  

#### `n2i.py`
- Manages Noise2Inverse training  
- Supports U-Net and DnCNN  
- Handles K-fold splits and logging  

#### `n2i_dataset.py`
- PyTorch dataset class  
- Loads noisy projections and generates pairs  

---

## Experimental Framework

### Included Experiments

- `exp1-opt.py`: Projection/iteration optimization  
- `exp2-time.py`: Runtime benchmarks  
- `exp3-sep.py`: Detector separation impact  
- `exp4-over.py`: Detector overlap analysis  
- `exp5-curv.py`: Detector curvature study  

Each experiment outputs results in CSV and saves some reconstructions which can then be plotted.

### Results & Output

- **Volumes**: Saved in `data/` as `.npy`  
- **Models**: Trained weights in `runs/`  
- **Metrics & Logs**: Stored in `results/`  
- **Visuals**: PNG plots and 3D renders