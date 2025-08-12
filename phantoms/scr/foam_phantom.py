####################################################################################################
#                                           Foam Phantom                                           #
####################################################################################################

"""
    This script will generate and save a simple phantom for simulation purposes.
    The phantom to generate will be a big cylinder, filled with small spheres
    in the inside, resembling a foam like texture.
    This spheres have different sizes and are randomly placed all over the phantom
    structure, there is also an option to control if they overlap based on
    a probability. 
"""

import os
import time
import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt

from collections import namedtuple


####################################################################################################
#                                             CONSTANTS                                            #
####################################################################################################

SAVE_PAHNTOM = os.path.abspath("./phantoms/file/")
SAVE_IMAGE = os.path.abspath("./phantoms/png/")
PHANTOM_NAME = "foam_phantom"

PHANTOM_PIXELS = 512
INTENSITY = 1

RADIUS_CYLINDER = 0.5
CENTER_CYLINDER = (0.5, 0.5)

NUM_SPHERES = 1000
OVERLAPPING = 0


####################################################################################################
#                                              CLASS                                               #
####################################################################################################

class FoamGenerator:
    """
    Generates and saves a foam phantom by geometrically checking for distance between center
    and radius of each bubble and placing them where the bubble can fit.

    A foam phantom is a 3D volume consisting of a cylinder filled with spherical voids (bubbles).
    The spheres are randomly placed according to geometric constraints.

    Args:
        ph_pixels: number of pixels of the phantom in each dimension
        num_spheres: number of small spheres (bubbles) inside the phantom
        prob_overlap: probability (0-1) of the spheres overlapping with each other
        intensity: intensity value of the phantom material (default: 1)
    """
    def __init__(self, ph_pixels: int = 256, num_spheres: int = 1000, prob_overlap: float = 0, intensity: float = 1):
        self.ph_pixels = ph_pixels
        self.num_spheres = num_spheres
        self.prob_overlap = prob_overlap
        self.intensity = intensity
        self.phantom = None

    def cylinder(self, im: npt.NDArray, center, radius: float, intensity: float = 1):
        """
        Create the phantom cilider and structure

        Returns:
            im (npt.NDArray): The phantom with the cylinder object
        """
        # Ensure we are working with a 3D phantom
        assert len(im.shape) == 3, "Image must be 3D"
        xx, yy, zz = im.shape
        center_pixels = (int(round(center[0] * self.ph_pixels)), int(round(center[1] * self.ph_pixels)))
        radius_pixels = int(round(radius * self.ph_pixels))
        x_coords, y_coords = np.meshgrid(np.arange(xx), np.arange(yy))
        dist_squared = (x_coords - center_pixels[0]) ** 2 + (y_coords - center_pixels[1]) ** 2
    
        mask = dist_squared <= radius_pixels ** 2
        for z in range(zz):
            im[:, :, z][mask] = intensity

        return im

    @staticmethod
    def inside_foam(foam_center, sphere_center):
        return (foam_center[0] - sphere_center[0])**2 + (foam_center[1] - sphere_center[1])**2 <= 0.5**2

    def distance_to_border(self, foam_center, foam_radius, sphere_center):
        distance_radius_foam = foam_radius - np.sqrt((foam_center[0] - sphere_center[0]) ** 2 + (foam_center[1] - sphere_center[1]) ** 2)
        distance_height = min(sphere_center[2], 1 - sphere_center[2])
        return np.min([distance_radius_foam, distance_height]) - 1 / self.ph_pixels

    def distances_centers(self, buffer, sphere_center, overlap: bool = False):
        distance_border = self.distance_to_border(CENTER_CYLINDER, RADIUS_CYLINDER, sphere_center)
        if distance_border <= 0:
            return None
        distances = [distance_border]

        for s in buffer:
            dist_radius = np.sqrt((s.center_x - sphere_center[0]) ** 2 + (s.center_y - sphere_center[1]) ** 2 + (s.center_z - sphere_center[2]) ** 2)
            dist = max(dist_radius - s.radius, 0)
            if overlap:
                dist = dist * (1 + np.random.rand() * 3)
            if dist <= 0:
                return None
            distances.append(dist)
        return distances

    def print_sphere(self, im, center, radius):
        """
        Create a spherical void in the phantom by setting intensity to 0.
        
        Args:
            im (npt.NDArray): 3D numpy array representing the phantom
            center: (x,y,z) normalized coordinates (0-1) of sphere center
            radius: normalized radius of the sphere
            
        Returns:
            im (npt.NDArray): Updated phantom with the spherical void
        """
        # Convert normalized coordinates to pixel coordinates
        cx, cy, cz = [int(round(c * self.ph_pixels)) for c in center]
        radius_pixels = int(round(radius * self.ph_pixels))
        
        # Get bounds of the cube containing the sphere, with boundary checking
        x_min = max(0, cx - radius_pixels)
        x_max = min(im.shape[0], cx + radius_pixels + 1)
        y_min = max(0, cy - radius_pixels)
        y_max = min(im.shape[1], cy + radius_pixels + 1)
        z_min = max(0, cz - radius_pixels)
        z_max = min(im.shape[2], cz + radius_pixels + 1)
        
        # Carve out the sphere by setting points to zero
        for x in range(x_min, x_max):
            for y in range(y_min, y_max):
                for z in range(z_min, z_max):
                    if (x - cx)**2 + (y - cy)**2 + (z - cz)**2 <= radius_pixels**2:
                        im[x][y][z] = 0
                        
        return im
    
    def plot_slices(self):
        """
        Plot and save representative slices from the phantom for visualization.
        Generates a 2x2 grid showing slices at different positions through the volume.
        """
        # Select slices at various depths (near start, 1/4, middle, 3/4)
        slices = [2, self.ph_pixels // 4, self.ph_pixels // 2, (3 * self.ph_pixels) // 4]
        
        # Create figure and plot all slices in a single loop
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        for i, (ax, slice_idx) in enumerate(zip(axes.flatten(), slices)):
            ax.imshow(self.phantom[slice_idx, :, :], cmap="gray")
            ax.set_title(f"Slice {slice_idx}")
            ax.axis("off")

        # Save figure with appropriate naming
        plt.tight_layout()
        suffix = "_overlap" if self.prob_overlap > 0 else ""
        plt.savefig(os.path.join(SAVE_IMAGE, f"{PHANTOM_NAME}{suffix}.png"))
        plt.show()

    def create_phantom(self):
        """
        Create a foam-like phantom consisting of a cylinder with spherical voids.
        
        Returns:
            numpy.ndarray: The generated 3D phantom array
        """
        # Initialize 3D volume and sphere data structure
        phantom = np.zeros((self.ph_pixels, self.ph_pixels, self.ph_pixels))
        sphere = namedtuple("sphere", ["center_x", "center_y", "center_z", "radius"])
        buffer = []
        
        # Create the base cylindrical structure
        self.phantom = self.cylinder(phantom, CENTER_CYLINDER, RADIUS_CYLINDER)
        
        # Generate and place spherical voids
        generated_spheres = 0
        while generated_spheres < self.num_spheres:
            # Generate random sphere position and check overlap flag
            sphere_center = np.random.uniform(2 / self.ph_pixels, 1 - 2 / self.ph_pixels, 3)
            overlap = np.random.rand() < self.prob_overlap
            
            # Skip if sphere is outside cylinder or conflicts with existing spheres
            if not self.inside_foam(CENTER_CYLINDER, (sphere_center[0], sphere_center[1])):
                continue
                
            distances = self.distances_centers(buffer, sphere_center, overlap)
            if distances is None:
                continue
            
            # Calculate radius and create the void
            min_radius = 1 / self.ph_pixels
            max_radius = min(min(distances), RADIUS_CYLINDER * 0.2)
            sphere_radius = np.random.uniform(low=min_radius, high=max_radius)
            self.phantom = self.print_sphere(self.phantom, sphere_center, sphere_radius)
            
            # Store sphere data and update progress
            buffer.append(sphere(sphere_center[0], sphere_center[1], sphere_center[2], sphere_radius))
            generated_spheres += 1
            if generated_spheres % 1000 == 0:
                print(f"Generated {generated_spheres} / {self.num_spheres} spheres")

        # Prepare and save final phantom
        self.phantom = self.phantom.transpose(2, 0, 1)
        self.plot_slices()

        # Downscale the phantom
        cut = self.phantom.shape[0] // 2
        self.phantom = self.phantom[:cut, :, :]
        print(f"[INFO] Phantom down-scaled to {self.phantom.shape} for CPU usage")
        
        # Save output file with appropriate name
        filename = f"{PHANTOM_NAME}{'_overlap' if self.prob_overlap > 0 else ''}.npy"
        np.save(os.path.join(SAVE_PAHNTOM, filename), self.phantom)
        print(f"Phantom saved as {filename} in {SAVE_PAHNTOM}")
        return self.phantom
    
####################################################################################################
#                                               MAIN                                               #
####################################################################################################

if __name__ == "__main__":
	### PHANTOM ###
    print("Generating Foam Phantom ...")
    if OVERLAPPING > 0:
        print("Applying overlapping")
    start = time.time()
    generator = FoamGenerator(ph_pixels=PHANTOM_PIXELS, num_spheres=NUM_SPHERES, prob_overlap=OVERLAPPING)
    phantom_foam = generator.create_phantom()
    print(f"Finished, time: {(time.time() - start)}")