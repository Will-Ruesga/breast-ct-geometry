####################################################################################################
#                                       Calibration Phantom                                        #
####################################################################################################

"""
    This script will generate and save a simple phantom for simulation purposes.
    The phantom to generate will be a big cylinder, with smaller symmetrically
    placed cylinders inside. The small cylinders have different values, representing
    different materials.
"""

import os
import time
import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt


####################################################################################################
#                                             CONSTANTS                                            #
####################################################################################################

SAVE_PAHNTOM = os.path.abspath("/phantoms/file/")
SAVE_IMAGE = os.path.abspath("/phantoms/png/")
PHANTOM_NAME = "calibration_phantom"

PHANTOM_PIXELS = 512
INTENSITY = 1

CYL_CENTER = (0.5, 0.5)
CYL_RADIUS = 0.5

NUM_SCYL = 4
RAD_SCYL = 0.1
MODE = "holes" # "none", "cones", "holes"


####################################################################################################
#                                              CLASS                                               #
####################################################################################################

class CalibrationGenerator:
    """
    Generates and saves a calibration phantom with a large cylinder and smaller internal cylinders
    each corresponding to a different material.

    Args:
        ph_pixels: number of pixels in the phantom
        cyl_rad: radius of the large outer cylinder (as fraction of image dimensions)
        num_scyl: number of small cylinders inside the phantom
        rad_scyl: radius of small cylinders (as fraction of image dimensions)
        mode: determines the structure of inner cylinders:
              "none" - regular cylinders
              "cones" - conical cylinders
              "holes" - cylinders with random holes
        intensity: intensity value for the main cylinder
    """
    def __init__(self, ph_pixels: int = 512, cyl_rad: float = 0.5, num_scyl: int = 4,
                 rad_scyl: float = 0.1, mode: str = "none", intensity: float = 1):
        # Set the phantom dimensions
        self.ph_pixels = ph_pixels  # Number of pixels in each dimension
        self.cyl_rad = cyl_rad      # Radius of main cylinder as fraction of image size

        # Set inner cylinder properties
        self.num_scyl = num_scyl    # Number of small cylinders
        self.rad_scyl = rad_scyl    # Radius of small cylinders
        self.mode = mode            # Cylinder structure mode (none, cones, holes)
        
        # Set material property
        self.intensity = intensity  # Intensity value for the main cylinder

        # Initialize phantom array (will be set later)
        self.phantom = None

    def cylinder(self, im: npt.NDArray, center):
        """
        Create the phantom cylinder and structure.
        """
        assert len(im.shape) == 3, "Image must be 3D"
        xx, yy, zz = im.shape
        center_pixels = (int(round(center[0] * self.ph_pixels)), int(round(center[1] * self.ph_pixels)))
        radius_pixels = int(round(self.cyl_rad * self.ph_pixels))
        x_coords, y_coords = np.meshgrid(np.arange(xx), np.arange(yy))
        dist_squared = (x_coords - center_pixels[0]) ** 2 + (y_coords - center_pixels[1]) ** 2

        mask = dist_squared <= radius_pixels ** 2
        for z in range(zz):
            im[:, :, z][mask] = self.intensity
        return im

    def inner_cylinders(self):
        """
        Create the smaller cylinders that will be inside the large cylinder, with options for
        verticality and holes.
        """
        # Get positions
        centers = self.distribute_points_on_circle()

        # Generate the inner cylinders
        mat_val = np.linspace(0, 1, self.num_scyl + 1, endpoint=False)
        mat_values = mat_val[1:]
        r_cylinders_pix = int(round(self.rad_scyl * self.ph_pixels))
        hole_size = int(0.05 * self.ph_pixels)  # Hole size is 5% of PHANTOM_PIXELS

        for i in range(self.num_scyl):
            if self.mode == "holes":
                hole_intervals = []
                num_holes = np.random.randint(1, 4)  # Randomly choose 1 to 3 holes
                for _ in range(num_holes):
                    start = np.random.randint(0, self.ph_pixels - hole_size)
                    hole_intervals.append((start, start + hole_size))

            for z in range(self.ph_pixels):
                if self.mode == "holes" and any(start <= z < end for start, end in hole_intervals):
                    continue

                current_radius = r_cylinders_pix
                if self.mode == "cones":
                    current_radius = int(round(r_cylinders_pix * (1 - z / self.ph_pixels)))

                for x in range(centers[i][0] - current_radius, centers[i][0] + current_radius + 1):
                    for y in range(centers[i][1] - current_radius, centers[i][1] + current_radius + 1):
                        if ((x - centers[i][0]) ** 2) + ((y - centers[i][1]) ** 2) <= current_radius ** 2:
                            self.phantom[x][y][z] = mat_values[i]


    def distribute_points_on_circle(self):
        """
        Given a number of points, distribute them evenly in the perimeter of a circle.
        Returns the points in pixel format.
        """
        points = []
        for i in range(self.num_scyl):
            angle = np.pi * 2 / self.num_scyl * i
            x = int(round((self.cyl_rad / 2 * np.cos(angle) * self.ph_pixels) + self.ph_pixels / 2))
            y = int(round((self.cyl_rad / 2 * np.sin(angle) * self.ph_pixels) + self.ph_pixels / 2))
            points.append((x, y))
        return points
    
    def plot_slices(self):
        """
        Plot and save selected slices from the generated phantom.
        """
        # Define the slice indices to visualize
        slices = [2, self.ph_pixels // 4, self.ph_pixels // 2, (3 * self.ph_pixels) // 4]
        titles = [f"Slice {s}" for s in slices]

        # Create a figure and plot the slices
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        
        for ax, slice_idx, title in zip(axes.flatten(), slices, titles):
            ax.imshow(self.phantom[slice_idx, :, :], cmap="gray")
            ax.set_title(title)
            ax.axis("off")  # Hide axis ticks and labels for a cleaner look

        # Save the figure
        plt.tight_layout()
        if self.mode == "holes":
            self.phantom = self.phantom.transpose(2, 0, 1)
            plt.savefig(os.path.join(SAVE_IMAGE, PHANTOM_NAME + "_holes.png"))
        elif self.mode == "cones":
            plt.savefig(os.path.join(SAVE_IMAGE, PHANTOM_NAME + "_conles.png"))
        else:
            plt.savefig(os.path.join(SAVE_IMAGE, PHANTOM_NAME + ".png"))
        
        plt.show()

    def create_phantom(self):
        """
        Create and save the phantom.
        """
        phantom = np.zeros((self.ph_pixels, self.ph_pixels, self.ph_pixels), dtype=np.float32)

        # Generate the big cylinder
        self.phantom = self.cylinder(phantom, CYL_CENTER)

        # Generate inner cylinders
        self.inner_cylinders()

        # Plot phantom
        self.phantom = self.phantom.transpose(2, 0, 1)
        self.plot_slices()

        # Downscale the phantom
        cut = self.phantom.shape[0] // 2
        self.phantom = self.phantom[:cut, :, :]
        
        # Save phantom
        if self.mode == "holes":
            np.save(os.path.join(SAVE_PAHNTOM, PHANTOM_NAME + "_holes.npy"), self.phantom)
        elif self.mode == "cones":
            np.save(os.path.join(SAVE_PAHNTOM, PHANTOM_NAME + "_cones.npy"), self.phantom)
        else:
            np.save(os.path.join(SAVE_PAHNTOM, PHANTOM_NAME + ".npy"), self.phantom)

        return self.phantom


####################################################################################################
#                                               MAIN                                               #
####################################################################################################

if __name__ == "__main__":
	### PHANTOM ###
    print(f"Generating Calibration Phantom ... \n Verticality mode: {MODE}")
    start = time.time()
    generator = CalibrationGenerator(ph_pixels=PHANTOM_PIXELS, cyl_rad=CYL_RADIUS, num_scyl=NUM_SCYL,
                                     rad_scyl=RAD_SCYL, mode=MODE, intensity=INTENSITY)
    phantom_foam = generator.create_phantom()
    print(f"Finished, time: {(time.time() - start)}")
