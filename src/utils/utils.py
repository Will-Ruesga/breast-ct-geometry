""""
Utility functions for plotting to provide insight into the geometry of the scanning setup 
and the reconstruction process.
    
These functions are designed to work with data from the ASTRA toolbox and work with numpy only.

The functions include:
- plot_trajectory: Visualizes the 3D trajectory of the source and detector
- plot_panel_distribution: Visualizes the distribution of detectors in a panel
- plot_panel_curvature: Plots the curvature of the detector panel and its centers
- plot3d_2sync_3vol: Interactive plot for viewing synchronized slices of 2 3D volumes 
    and one 3D not synchronized
    The intended use is to compare: 
        [phantom, projections (not sync), and reconstruction]
- plot3d_3sync_vol: Interactive plot for viewing synchronized slices of three 3D volumes
    The intended use is to compare:
        [phantom, reconstruction, and difference]
"""
import re
import numpy as np
import matplotlib as mpl
import matplotlib.cm as cm
import matplotlib.pyplot as plt

from matplotlib.widgets import Slider
from itertools import product, combinations


########################################
# Font sleection
########################################
plt.rcParams.update({
    "font.family":   "serif",
    "mathtext.fontset": "cm",      # use Computer Modern for math
    "font.serif":    ["cmr10"],    # use cmr10 for serif text
    "text.usetex":       True,   # ← force mathtext for tick labels
    "axes.unicode_minus":      True,       # ← use the proper “−” glyph
})

# mpl.rcParams.update({
#     "font.family":               ["CMU Serif", "serif"],
#     "mathtext.fontset":          "cm",
#     "font.serif":                ["CMU Serif"],
#     "text.usetex":               False,
#     "axes.formatter.use_mathtext": True,
#     "axes.unicode_minus":        True,
# })



########################################
# Parse settings.txt
########################################
def parse_settings(filepath):
    params = {}

    with open(filepath, 'r') as f:
        for raw in f:
            line = raw.strip()
            # skip empty lines or any header/footer lines made of dashes
            if not line or re.fullmatch(r"-+", line):
                continue

            # only process lines containing a colon
            if ':' in line:
                key, val = [p.strip() for p in line.split(':', 1)]

                # attempt numeric conversion
                if re.fullmatch(r"\d+", val):
                    val = int(val)
                else:
                    try:
                        val = float(val)
                    except ValueError:
                        pass

                params[key] = val

    return params


########################################
# Print function
########################################
def print_boxed(lines, title=True):
        # Compute content width
        width = max(len(line) for line in lines)

        # Top border
        print("+" + "-" * (width + 2) + "+")
        if title:
            # Print title line
            print(f"| {lines[0].center(width)} |")
            print("+" + "-" * (width + 2) + "+")

        # Print content lines
            for line in lines[1:]:
                print(f"| {line.ljust(width)} |")
        else:
            for line in lines:
                print(f"| {line.ljust(width)} |")

        # Bottom border
        print("+" + "-" * (width + 2) + "+")

########################################
# Plot loss
########################################
def plot_loss(loss: np.ndarray, save: bool=False, path: str=None, fig_name: str=None):
    """
    Plots the training loss over iterations, with final-loss annotation.

    Args:
        loss (np.ndarray): Array of loss values.
        save (bool): Whether to save the figure to disk.
        path (str): File path to save the figure if save=True.
        fig_name (str): Title for the figure.
        iter_per_epoch (int): Number of iterations in one epoch.
        epoch_tick_interval (int): Show a tick every this many epochs.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot loss curve
    ax.plot(loss, 'b-', linewidth=2)
    
    # Final loss and horizontal line
    final_loss = loss[-1]
    ax.hlines(final_loss,
              xmin=0,
              xmax=len(loss)-1,
              colors='r',
              linestyles='--',
              linewidth=2,
              label=f'Final Loss = {final_loss:.6f}')
    # Mark final point
    ax.plot(len(loss)-1,
            final_loss,
            'ko',
            markersize=6)
    
    # Configure x-axis: iterations → epochs, ticks every epoch_tick_interval epochs
    # max_iter = len(loss) - 1
    # step = iter_per_epoch * epoch_tick_interval
    # ticks = np.arange(0, max_iter + 1, step)
    # epoch_labels = (ticks / iter_per_epoch).astype(int)
    
    # ax.set_xticks(ticks)
    # ax.set_xticklabels(epoch_labels)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Loss")
    
    # Title and grid
    if fig_name:
        ax.set_title(fig_name)
    ax.grid(True, alpha=0.3)
    
    ax.legend(loc='upper right')
    fig.tight_layout()
    
    # Save or show
    if save:
        plt.savefig(path, dpi=300)
    else:
        plt.show()
    
########################################
# Plot trajectory
########################################
def plot_trajectory(vectors: np.ndarray, grid: bool=True, save:bool=False, 
                    path: str="./", fig_name: str=None):
    """
    Plots the trajectory described by the given ASTRA geometry `vectors`

    Args:
        vectors (np.ndarray): Vectors describing the projection geometry
        grid (bool): Whether to display grid lines on the plot
        save (bool): Whether to save the plot instead of displaying it
        path (str): Path to save the plot if save is True
        fig_name (str): Optional title for the entire figure
    """
    if vectors.shape[1] != 12:
        raise ValueError("The vectors array must have 12 columns for a valid 3D visualization")

    # Extract source and detector coordinates
    x_s, y_s, z_s = vectors[:, 0], vectors[:, 1], vectors[:, 2]
    x_d, y_d, z_d = vectors[:, 3], vectors[:, 4], vectors[:, 5]

    # Plot
    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(111, projection="3d")

    if fig_name:
        fig.suptitle(fig_name, fontsize=14)

    # Plot source and detector trajectories
    ax.plot(x_s, y_s, z_s, "o-", label="Source Trajectory", color="blue")
    ax.plot(x_d, y_d, z_d, "x-", label="Detector Trajectory", color="orange")

    # Plot the pahtom bounding box
    r = [-256, 256]
    vertices = np.array(list(product(r, r, r)))
    for s, e in combinations(vertices, 2):
        if np.sum(np.abs(s - e)) == 512:
            ax.plot3D(*zip(s, e), color="black", alpha=0.5)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("3D Cone-Beam Trajectory \& Phantom Bounding Box")
    ax.legend()
    ax.grid(grid)

    if save:
        plt.savefig(path, bbox_inches="tight", dpi=300)
    else:
        plt.show()


########################################
# Plot panel distribution
########################################
def plot_panel_distribution(vectors: np.ndarray, n_projs: int, p_shape: tuple, d_shape: tuple, 
                            sep: tuple, save:bool=False, path:str=None, fig_name: str=None):
    """
    Visualizes detector partitioning with the full detector and sub-detectors using data from vectors

    Args:
        vectors (np.ndarray): Vectors describing the projection geometry
        n_projs (int): Number of projection angles per detector
        p_shape (tuple): Size (height, width) of the full detector panel
        d_shape (tuple): Size of each individual detector (height, width)
        save (bool): Whether to save the plot instead of displaying it
        path (str): Path to save the plot if save is True
        fig_name (str): Optional title for the entire figure
    """
    # Calculate total number of detectors
    dets = vectors.shape[0] // n_projs

    # Extract detector centers (x,y) from the vectors array
    # In vectors: index 3 is x, index 5 is z (which we use as y)
    detector_centers = []
    for d in range(dets):
        x, y = vectors[d * n_projs, [3, 5]]
        detector_centers.append((x, y))

    # Calculate full panel dimensions
    panel_height, panel_width = p_shape

    fig, ax = plt.subplots(figsize=(10, 8))

    if fig_name:
        fig.suptitle(fig_name, fontsize=14)

    # Draw full detector outline
    ax.add_patch(plt.Rectangle((-panel_width/2, -panel_height/2),
                               panel_width, panel_height,
                               fill=False, edgecolor="blue",
                               linestyle="--", linewidth=2))

    colors = cm.rainbow(np.linspace(0, 1, len(detector_centers)))

    if detector_centers:
        center_x = sum(x for x, _ in detector_centers) / len(detector_centers)
        center_y = sum(y for _, y in detector_centers) / len(detector_centers)

        for i, (x, y) in enumerate(detector_centers):
            adj_x = x - center_x
            adj_y = y - center_y
            sub_h, sub_w = d_shape
            ax.add_patch(plt.Rectangle((adj_x - sub_w/2, adj_y - sub_h/2),
                                       sub_w, sub_h,
                                       fill=False, edgecolor=colors[i],
                                       linewidth=2))
            ax.text(adj_x, adj_y, f"D{i+1}",
                    ha="center", va="center",
                    color="black", fontweight="bold")

    margin = 50
    ax.set_xlim(-panel_width/2 - margin, panel_width/2 + margin)
    ax.set_ylim(-panel_height/2 - margin, panel_height/2 + margin)
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    ax.set_title(f"Detector Distribution with Separation: (x, y) = ({sep[0]}, {sep[1]})")
    ax.grid(True)
    ax.axhline(y=0, color="k", linestyle="-", alpha=0.3)
    ax.axvline(x=0, color="k", linestyle="-", alpha=0.3)
    ax.set_aspect("equal")

    if save:
        if not path:
            path = "detector_panel_distribution.png"
        plt.savefig(path, bbox_inches="tight")
        print(f"Plot saved to {path}")
    else:
        plt.show()


########################################
# Plot panel curvature
########################################
def plot_panel_curvature(dist: int, vectors: np.ndarray, n_projs: int, d_shape: tuple, cols: int, 
                         curv: float, save: bool=False, path: str=None, fig_name: str=None):
    """
    Plots the top-view positions of detector centers and their sizes, including curvature lines

    Args:
        dist (int): Object to Detector Distance
        vectors (torch.Tensor or numpy.ndarray): Vectors describing the projection geometry
        n_projs (int): Number of projections per detector
        d_shape (tuple): Size of each individual detector (height, width)
        cols (int): Number of detector columns
        curv (float): Angle at which the detector panel curves (degrees)
        save (bool): Whether to save the plot instead of displaying it
        path (str): Path to save the plot if save is True
        fig_name (str): Optional title for the entire figure
    """
    if cols % 2:
        p_center = vectors[(cols//2) * n_projs, [3, 4]]
    else:
        det_n1 = vectors[int(cols/2 - 0.5) * n_projs, [3, 4]]
        det_n2 = vectors[int(cols/2 + 0.5) * n_projs, [3, 4]]
        p_center = [np.mean([det_n1[0], det_n2[0]]), -dist]

    ln_length = cols * max(d_shape)
    rads = np.deg2rad(curv)

    center_x = [p_center[0] - ln_length, p_center[0] + ln_length]
    center_y = [p_center[1], p_center[1]]
    left_x = [p_center[0] - ln_length, p_center[0]]
    left_y = [p_center[1] + ln_length * np.sin(rads), p_center[1]]
    right_x = [p_center[0] + ln_length, p_center[0]]
    right_y = [p_center[1] + ln_length * np.sin(rads), p_center[1]]

    fig, ax = plt.subplots(figsize=(10, 8))

    if fig_name:
        fig.suptitle(fig_name, fontsize=14)

    ax.plot(center_x, center_y, "--", color="black", label="0°")
    ax.plot(left_x, left_y, "--", color="blue", label=r"Angle $\rightarrow$ 5°")
    ax.plot(right_x, right_y, "--", color="blue", label="_")

    colors = cm.rainbow(np.linspace(0, 1, cols))
    for col in range(cols):
        d_center = vectors[col * n_projs, [3, 4]]
        ax.plot(d_center[0], d_center[1], "o", label="_", color=colors[col])

    y_margin = cols * 150
    ax.set_ylim(p_center[1] - y_margin, p_center[1] + y_margin)
    ax.set_xlim(p_center[0] - y_margin, p_center[0] + y_margin)
    ax.set_title(r"Detector Panel Curvature (view $\rightarrow$ z plane)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.legend()

    if save:
        if not path:
            path = "top_view_detector_curvature.png"
        plt.savefig(path, bbox_inches="tight")
        print(f"Plot saved to {path}")
    else:
        plt.show()


########################################
# Plot 2 3D volumes synchronized
########################################
def plot3d_2sync_2vol(vol1: np.ndarray, vol2: np.ndarray, axis: int = 0, vol_names: list = None,
    cmap: str = "gray", min_max: bool = False, fig_name: str = None):
    """
    Creates an interactive plot for viewing synchronized slices of two 3D volumes side by side

    Args:
        vol1, vol2 (np.ndarray): 3D volumes to visualize
        axis (int): Axis along which to slice (0, 1, or 2) for both volumes
        vol_names (list of str): Optional names for [vol1, vol2]
        cmap (str): Colormap for visualization
        min_max (bool): If True, scale each subplot to its own min/max; otherwise no vmin/vmax
        fig_name (str): Optional figure title
    """
    # sanity checks
    for v in (vol1, vol2):
        if v.ndim != 3:
            raise ValueError("All inputs must be 3D volumes")
    if axis not in (0,1,2):
        raise ValueError("axis13 must be 0, 1 or 2")
    if vol_names is None:
        vol_names = ["Vol 1", "Vol 2"]

    # vmin/vmax
    if min_max:
        vmins_maxs = [(v.min(), v.max()) for v in [vol1, vol2]]
    else:
        vmins_maxs = [(0, 1), (0, 1)]#[(None, None), (None, None)]#

    # number of slices
    n1 = vol1.shape[axis]
    n2 = vol2.shape[axis]

    # helper to extract slice
    def get_slice(vol, idx):
        if axis == 0:
            return vol[idx,:,:]
        elif axis == 1:
            return vol[:,idx,:]
        else:
            return vol[:,:,idx]

    # map index from vol1→vol2
    def scale_idx(i):
        if n1 <= 1:
            return 0
        prop = i / (n1 - 1)
        return int(round(prop * (n2 - 1)))

    # set up figure + axes
    fig, axs = plt.subplots(1, 2, figsize=(12,6))
    plt.subplots_adjust(bottom=0.2)
    if fig_name:
        fig.suptitle(fig_name, fontsize=14, y=0.95)

    # update function
    def update(val):
        i1 = int(val)
        i2 = scale_idx(i1)
        for ax, vol, idx, (vmin,vmax), name in zip(
            axs, (vol1,vol2), (i1,i2), vmins_maxs, vol_names
        ):
            # remove prior image
            for im in ax.get_images():
                im.remove()
            img = ax.imshow(get_slice(vol, idx), cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"{name}: {idx}/{vol.shape[axis]-1}")
            ax.axis("off")
        fig.canvas.draw_idle()

    # slider
    init = n1 // 2
    axsl = plt.axes([0.25, 0.1, 0.5, 0.03])
    slider = Slider(axsl, "Slice", 0, n1-1, valinit=init, valstep=1, valfmt="%d")
    slider.on_changed(update)

    # keyboard nav: ←/→ for vol1
    def on_key(evt):
        if evt.key in ("left","right"):
            step = -1 if evt.key=="left" else 1
            new = np.clip(int(slider.val)+step, 0, n1-1)
            slider.set_val(new)

    fig.canvas.mpl_connect("key_press_event", on_key)

    # instructions
    fig.text(0.5,0.02,"Use ← / → to scroll slices", ha="center", fontsize=10)

    # initial draw
    update(init)
    plt.show()

########################################
# Plot 3 3D volumes 2 synchronized
########################################
def plot3d_2sync_3vol(vol1: np.ndarray, vol2: np.ndarray, vol3: np.ndarray, axis13: int=0, 
                      axis2: int=1, vol_names: str=None, cmap: str="gray", 
                      min_max: bool=False, fig_name: str=None):
    """
    Creates an interactive plot for viewing synchronized slices of three 3D volumes side by side

    Args:
        vol1, vol2, vol3 (np.ndarray): 3D volumes to visualize
        axis13, axis2, axis13 (int): Axes along which to slice (0, 1, or 2), vol1 and vol3 share axis
        vol_names (list): Optional list of names for the volumes
        cmap (str): Colormap for visualization
        min_max (bool): Scale colormap based on min/max values
        fig_name (str): Optional figure title
    """
    # Verify volumes are 3D
    if not all(vol.ndim == 3 for vol in [vol1, vol2, vol3]):
        raise ValueError("Input volumes must be 3D arrays")

    # Set up vmin and vmax for each volume
    if min_max:
        vmins_maxs = [(vol.min(), vol.max()) for vol in [vol1, vol2, vol3]]
    else:
        # Set default vmin and vmax to None
        vmins_maxs = [(0, 1), (None, None), (0, 1)]

    # Get dimensions for slicing
    volumes = [vol1, vol2, vol3]
    axes = [axis13, axis2, axis13]
    if vol_names is None:
        # Set default volume names if not provided
        vol_names = ["Volume 1", "Volume 2", "Volume 3"]
    n_slices = [vol.shape[axis] for vol, axis in zip(volumes, axes)]
    
    # Helper function to get slice based on axis
    def get_slice(vol, axis, slice_idx):
        if axis == 0: return vol[slice_idx, :, :]
        elif axis == 1: return vol[:, slice_idx, :]
        else: return vol[:, :, slice_idx]
 
    # Interactive viewing with sliders
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    plt.subplots_adjust(bottom=0.25)
    
    if fig_name:
        fig.suptitle(fig_name, fontsize=14, y=0.98)
    
    # Initial slices are the middle
    initial_slices = [n // 2 for n in n_slices]
    
    # Function to update slice display
    def update_slice(idx, slice_val):
        ax = axs[idx]
        vol = volumes[idx]
        axis = axes[idx]
        vol_name = vol_names[idx]
        n_slice = n_slices[idx]
        vmin, vmax = vmins_maxs[idx]
        
        if ax.images:
            ax.images[0].remove()
            
        img = ax.imshow(get_slice(vol, axis, slice_val), cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(f"{vol_name}: Slice {slice_val}/{n_slice-1}")
        ax.axis("off")
        
        if not hasattr(fig, f"colorbar{idx}"):
            setattr(fig, f"colorbar{idx}", plt.colorbar(img, ax=ax))
        
        fig.canvas.draw_idle()
    
    # Create sliders
    slider_width = 0.15
    slider_axes = [plt.axes([0.15 + i*0.3, 0.15, slider_width, 0.03]) for i in range(3)]
    sliders = [
        Slider(ax, f"{name} Slice", 0, n-1, valinit=init, valstep=1, valfmt="%d")
        for ax, name, n, init in zip(slider_axes, vol_names, n_slices, initial_slices)
    ]
    
    # Flags to prevent recursive updates
    updating = False
    
    # Helper function to scale slice index between volumes with different slice counts
    def scale_slice_index(value, from_range, to_range):
        if from_range == 1:  # Handle edge case when range is 1
            return 0
        # Calculate proportional position and scale to new range
        proportion = value / (from_range - 1)
        return int(round(proportion * (to_range - 1)))
    
    # Update functions for sliders
    def make_update_func(idx):
        def update(val):
            nonlocal updating
            if updating:
                return
                
            updating = True
            slice_idx = int(sliders[idx].val)
            update_slice(idx, slice_idx)
            
            # Synchronize vol1 and vol3 sliders
            other_idx = 2 if idx == 0 else idx
            
            # Scale the slice index if the volumes have different dimensions
            if n_slices[idx] != n_slices[other_idx]:
                scaled_slice = scale_slice_index(slice_idx, n_slices[idx], n_slices[other_idx])
                sliders[other_idx].set_val(scaled_slice)
            else:
                sliders[other_idx].set_val(slice_idx)
                
            updating = False
            
        return update
    
    # Connect sliders to update functions
    for i, slider in enumerate(sliders):
        slider.on_changed(make_update_func(i))
    
    # Show initial slices
    for i, init_slice in enumerate(initial_slices):
        update_slice(i, init_slice)
    
    # Add key navigation
    def on_key(event):
        if event.key in ["left", "right"]:
            # For phantom and reconstruction (indexes 0 and 2)
            delta = -1 if event.key == "left" else 1
            
            # Update phantom (index 0)
            curr_val_0 = int(sliders[0].val)
            new_val_0 = max(0, min(n_slices[0]-1, curr_val_0 + delta))
            sliders[0].set_val(new_val_0)
            
            # Update reconstruction (index 2) with scaled value if needed
            if n_slices[0] != n_slices[2]:
                scaled_new_val = scale_slice_index(new_val_0, n_slices[0], n_slices[2])
                sliders[2].set_val(scaled_new_val)
            else:
                sliders[2].set_val(new_val_0)
                
        elif event.key in ["a", "d"]:
            # For projections (index 1)
            delta = -1 if event.key == "a" else 1
            curr_val = int(sliders[1].val)
            new_val = max(0, min(n_slices[1]-1, curr_val + delta))
            sliders[1].set_val(new_val)
    
    # Connect key events
    fig.canvas.mpl_connect("key_press_event", on_key)
    
    # Add keyboard navigation instructions
    instructions = (f"Navigation: Left/Right arrows for phantom and reconstruction, 'A'/'D' for projections.")
    fig.text(0.5, 0.05, instructions, ha="center", fontsize=10)
    
    plt.show()


########################################
# Plot 3 3D volumes all synchronized
########################################
def plot3d_3sync_vol(vol1: np.ndarray, vol2: np.ndarray, vol3: np.ndarray, vol_names: str=None, 
                     axis: int=0, cmap: str="gray", min_max: bool=False, fig_name: str=None):
    """
    Creates an interactive plot showing synchronized slices of three 3D volumes

    Args:
        vol1, vol2, vol3 (np.ndarray): Three 3D arrays to visualize
        vol_names (list): Optional list of names for the volumes
        axis (int): Axis along which to slice (default: 0)
        cmap (str): Colormap for visualization
        min_max (bool): Scale colormap based on min/max values
        fig_name (str): Optional figure title
    """
    # Verify volumes are 3D
    if not all(vol.ndim == 3 for vol in [vol1, vol2, vol3]):
        raise ValueError("Input volumes must be 3D arrays")


    # Set default volume names if not provided
    if vol_names is None:
        vol_names = ["Volme 1", "Volume 2", "Volume 3"]
    
    # Verify all volumes are 3D
    volumes = [vol1, vol2, vol3]
    if not all(vol.ndim == 3 for vol in volumes):
        raise ValueError("All input volumes must be 3D arrays")
    
    # Verify all volumes have the same shape
    if not (vol1.shape == vol2.shape == vol3.shape):
        raise ValueError("All volumes must have the same shape")
    
    # Set up vmin and vmax for each volume
    if min_max:
        vmins_maxs = [(vol.min(), vol.max()) for vol in volumes]
    else:
        vmins_maxs = [(0,1), (0,1), (0,1)]
    
    # Get dimensions for slicing
    n_slices = vol1.shape[axis]
    
    # Helper function to get slice based on axis
    def get_slice(vol, slice_idx):
        if axis == 0: return vol[slice_idx, :, :]
        elif axis == 1: return vol[:, slice_idx, :]
        else: return vol[:, :, slice_idx]
    
    # Interactive viewing with single slider
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    plt.subplots_adjust(bottom=0.25)
    
    if fig_name:
        fig.suptitle(fig_name, fontsize=14, y=0.98)
    
    # Initial slice is the middle
    initial_slice = n_slices // 2
    
    # Function to update all slices
    def update_slices(slice_val):
        for i, (ax, vol, vol_name, (vmin, vmax)) in enumerate(
            zip(axs, volumes, vol_names, vmins_maxs)):
            
            if ax.images:
                ax.images[0].remove()
                
            img = ax.imshow(get_slice(vol, slice_val), cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"{vol_name}: Slice {slice_val}/{n_slices-1}")
            ax.axis("off")
            
            if not hasattr(fig, f"colorbar{i}"):
                setattr(fig, f"colorbar{i}", plt.colorbar(img, ax=ax))
        
        fig.canvas.draw_idle()
    
    # Create single slider
    slider_ax = plt.axes([0.2, 0.1, 0.65, 0.03])
    slider = Slider(
        slider_ax, "Slice", 0, n_slices-1, 
        valinit=initial_slice, 
        valstep=1,
        valfmt="%d"
    )
    
    # Update function for slider
    def update(val):
        slice_idx = int(slider.val)
        update_slices(slice_idx)
    
    # Connect slider to update function
    slider.on_changed(update)
    
    # Show initial slices
    update_slices(initial_slice)
    
    # Add key navigation
    def on_key(event):
        if event.key == "right" or event.key == "up":
            new_slice = min(n_slices - 1, int(slider.val) + 1)
            slider.set_val(new_slice)
        elif event.key == "left" or event.key == "down":
            new_slice = max(0, int(slider.val) - 1)
            slider.set_val(new_slice)
    
    # Connect key events
    fig.canvas.mpl_connect("key_press_event", on_key)
    
    # Add keyboard navigation instructions
    instructions = "Navigation: Left/Right arrows to change slice"
    fig.text(0.5, 0.05, instructions, ha="center", fontsize=10)
    
    plt.show()
