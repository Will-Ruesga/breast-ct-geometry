"""
Class to simulate the AB-CT nu:view machine using ASTRA Toolbox.
"""
import math
import astra
import torch
import numpy as np

# Ratio between circular and spiral scan portions
RATIO = 779 / 2000  # TODO: Update with correct ratio


########################################
# Simulation class
########################################
class Simulation:
    def __init__(self,
                 p_shape: tuple=(512, 512),
                 d_matrix: tuple=(1, 2),
                 px_size: float=1.0,
                 so_dist: float=1000,
                 od_dist: float=1500,
                 z_min: float=0,
                 z_max: float=512,
                 n_spirals: float=2,
                 n_projs: int=100,
                 n_iter: int=100,
                 d_sep: tuple=(0, 0),
                 d_curv_angle: float=0,
                 warning: bool=True,):
        """
        Initialize ABCT simulation parameters

        Args:
            p_shape (tuple): Panel detector shape (height, width)
            d_matrix (tuple): Detector array configuration (rows, cols)
            px_size (float): Detector pixel size
            so_dist (float): Source-to-origin distance
            od_dist (float): Origin-to-detector distance
            z_min (float): Z-axis scan start
            z_max (float): Z-axis scan end
            n_spirals (int): Number of spiral rotations
            n_poroj_angles (int): Total number of projection angles
            n_iter (int): Reconstruction iterations
            d_sep (tuple): Detector separation (horizontal, vertical)
            d_curv_angle (float): Detector curvature angle (degrees)
            warning (bool): Print warnings about GPU usage
        """
        self.p_shape = p_shape
        self.d_matrix = d_matrix
        self.n_detectors = d_matrix[0] * d_matrix[1]
        self.px_size = px_size
        self.d_shape = (p_shape[0] // d_matrix[0], p_shape[1] // d_matrix[1])
        self.d_sep = d_sep
        self.d_curv_angle = d_curv_angle
        self.d_curv_rad = math.radians(d_curv_angle)

        self.n_projs = n_projs
        self.c_projs = int(round(RATIO * self.n_projs))
        self.s_projs = int(round((1 - RATIO) * self.n_projs))

        self.so_dist = so_dist
        self.od_dist = od_dist
        self.z_min = z_min
        self.z_max = z_max
        self.z_step = z_max / self.s_projs
        self.n_spirals = n_spirals

        # Create angle arrays
        self.c_alpha = np.linspace(0, 2 * math.pi, self.c_projs + 1, dtype=np.float32)[:-1]  # Circular scan angles
        self.s_alpha = np.linspace(0, 2 * math.pi * self.n_spirals, self.s_projs + 1, dtype=np.float32)[:-1]  # Spiral scan angles

        # If GPU
        if torch.cuda.is_available():
            if warning:
                print(f"[INFO] CUDA is available. Using GPU for reconstruction. Index: {torch.cuda.current_device()}")
            self.gpu_indices = torch.cuda.current_device()
        else:
            if warning:
                print("[INFO] CUDA is not available. Using CPU for reconstruction.")
            self.gpu_indices = None

        self.algorithm = "SIRT3D_CUDA"
        self.n_iter = n_iter


    ########################################
    # Compute projection vectors
    ########################################
    def get_vectors(self) -> np.ndarray:
        """
        Computes projection vectors for all detectors in the array
        Handles both circular and spiral scan geometries

        Returns:
            np.ndarray: Projection vectors of shape (n_projs x 12)
        """
        d_vectors = []
        d_positions = self._compute_detector_positions()

        for dr in range(self.d_matrix[0]):
            for dc in range(self.d_matrix[1]):
                flag = ("left" if dc < self.d_matrix[1] // 2 else
                        "center" if self.d_matrix[1] % 2 != 0 and dc == self.d_matrix[1] // 2 else
                        "right")
                d_center = d_positions[dr][dc]

                # Compute the projection angles vectors for each of the movements
                dc_vecs = self._compute_projs_vectors(self.c_projs, self.c_alpha, flag, d_center)
                ds_vecs = self._compute_projs_vectors(self.s_projs, self.s_alpha, flag, d_center, z_step=self.z_step)

                d_vectors.append(np.concatenate((dc_vecs, ds_vecs), axis=0))

        return np.concatenate(d_vectors, axis=0)

    ########################################
    def _compute_detector_positions(self) -> list:
        """
        Partitions a detector panel into a matrix of individual detectors with separation

        Returns:
            positions (list): (x, y) positions for each detector's center
        """
        rows, cols = self.d_matrix
        s_x, s_y = self.d_sep

        total_width = cols * self.d_shape[1] + (cols - 1) * s_x
        total_height = rows * self.d_shape[0] + (rows - 1) * s_y

        positions = [[None]*cols for _ in range(rows)]
        for r in range(rows):
            for c in range(cols):
                y = r*(self.d_shape[0]+s_y) - (total_height - self.d_shape[0])/2
                x = c*(self.d_shape[1]+s_x) - (total_width - self.d_shape[1])/2
                positions[r][c] = (x, y)
        return positions

    ########################################
    def _compute_projs_vectors(self, n_projs: int, alpha: np.ndarray, flag: str, 
                                     p2d_dist:tuple, z_step: int=0) -> np.ndarray:
        """
        Calculates projection vectors for each angle in a cone-beam CT acquisition

        Args:
            n_projs (int): Number of projection angles
            alpha (np.ndarray): Angles in radians
            flag (str): 'left', 'center', or 'right'
            p2d_dist (tuple): Detector center offset (x, y)
            z_step (float): Height increment per projection

        Returns:
            movement_vec (np.nadarray): Movement vectors of shape (n_projs x 12)
        """
        # Initialize movement vectors
        movment_vec = np.zeros([n_projs, 12], dtype=np.float32)

        # Compute the rotation matrixs for the curvature
        sin = math.sin(self.d_curv_rad)
        rm_left = np.array([[1, -sin, 0],
                            [sin, 1, 0],
                            [0, 0, 0]], dtype=np.float32)
        rm_rigth = np.array([[1, sin, 0],
                             [sin, 1, 0],
                             [0, 0, 0]], dtype=np.float32)

        # For each projenction angle
        for i, step in enumerate(alpha):
            z_pos = self.z_min - i*z_step

            # Compute sine and cosine
            c = math.cos(step)
            s = math.sin(step)

            # Compute source and panel detector positions
            src = np.array([self.so_dist * s, -self.so_dist * c, z_pos], dtype=np.float32)
            panel = np.array([self.od_dist * s, -self.od_dist * c, z_pos], dtype=np.float32)

            u = np.array([c / self.px_size, s / self.px_size, 0.0], dtype=np.float32)
            v = np.array([0.0, 0.0, 1.0 / self.px_size], dtype=np.float32)

            u_curv = np.matmul(u, rm_left) if flag=="left" else \
                     np.matmul(u, rm_rigth) if flag=="right" else u

            det = p2d_dist[0]*u_curv + p2d_dist[1]*v + panel

            movment_vec[i, :3]  = src
            movment_vec[i, 3:6] = det
            movment_vec[i, 6:9] = u_curv
            movment_vec[i, 9:12]= v

        return movment_vec


    ########################################
    # Compute geometry
    ########################################
    def geometry(self, phantom: np.ndarray, vectors: np.ndarray) -> tuple:
        """
        Creates ASTRA geometry and performs forward projection of the phantom

        Args:
            phantom (np.ndarray): 3D phantom data
            vectors (np.ndarray): Projection vectors
        Returns:
            tuple: Volume geometry, projector geometry, projection angles
        """
        # Convert phantom to numpy if necessary
        assert phantom.ndim == 3, f"Phantom shape mismatch: {phantom.ndim} != 3"

        vg = astra.create_vol_geom(phantom.shape[2], phantom.shape[1], phantom.shape[0])
        pg = astra.create_proj_geom("cone_vec", self.d_shape[0], self.d_shape[1], vectors)

        vol_id = astra.data3d.create("-vol", vg, phantom)
        projs_id = astra.data3d.create("-proj3d", pg)

        cfg_fp = astra.astra_dict("FP3D_CUDA")
        cfg_fp["VolumeDataId"]     = vol_id
        cfg_fp["ProjectionDataId"] = projs_id
        alg_id = astra.algorithm.create(cfg_fp)
        astra.algorithm.run(alg_id)

        projection_angles = astra.data3d.get(projs_id)

        # Clean up
        astra.algorithm.delete(alg_id)
        astra.data3d.delete(vol_id)
        astra.data3d.delete(projs_id)
        
        return vg, pg, projection_angles


    ########################################
    # Compute reconstruction
    ########################################
    def sirt_rec(self, vg, pg, projections) -> np.ndarray:
        """
        Reconstructs 3D volume from projection angles using the SIRT algorithm

        Args:
            vg (astra.VolumeGeometry): Volume geometry object
            pg (astra.ProjectorGeometry): Projector geometry object
            projections (np.ndarray): Projection angles

        Returns:
            np.ndarray: Reconstructed volume
        """
        if vg is None or pg is None or projections is None:
            raise ValueError("Geometry or projections not defined")

        recon_id       = astra.data3d.create("-vol", vg)
        projs_id = astra.data3d.create("-proj3d", pg, projections)

        cfg = astra.astra_dict(self.algorithm)
        cfg["ProjectionDataId"]     = projs_id
        cfg["ReconstructionDataId"] = recon_id
        if self.gpu_indices:
            cfg["option"] = {"GPUindex": self.gpu_indices}

        alg_id = astra.algorithm.create(cfg)
        astra.algorithm.run(alg_id, self.n_iter)

        recon_np = astra.data3d.get(recon_id)

        # Clean up
        astra.algorithm.delete(alg_id)
        astra.data3d.delete(recon_id)
        astra.data3d.delete(projs_id)
        
        # Return the reconstruction as a tensor
        return recon_np
    

    ########################################
    # K-Split
    ########################################
    def K_split(self, data: np.ndarray, K: int, split_vectors: bool = False) -> list[np.ndarray]:
        """
        Split a stack of projection angles into K interleaved sub-stacks, replicating the same split 
        across for each detector in the geometry, ensuring that each detector has the same number of 
        projection angles when splitting into sub-stacks of projection angles.

        Args:
            vectors (np.nparray): Projection vectors of shape -> [n_projs, 12]

        Returns:
            splits ([np.ndarray]): A list of length K containing the splited projection angles vectors
        """
        # Total number of projection angles
        total = self.n_projs * self.n_detectors

        # Check data correctness
        assert self.n_projs % K == 0, f"n_projs {self.n_projs} is not proportional to K {K}"
        if split_vectors:
            assert data.shape[0] == total, f"Data shape mismatch: {data.shape[0]} != {total}"
        else:
            assert data.shape[1] == total, f"Data shape mismatch: {data.shape[1]} != {total}"
        
        # For each split j, collect the indices of the projection angles
        splits = []
        for j in range(K):
            idx_list: list[int] = []
            # Iterate over each detector repeating the same split
            for det in range(self.n_detectors):
                start = det * self.n_projs
                idx_list.extend(start + np.arange(j, self.n_projs, K))
            idx_sorted = sorted(idx_list)

            # Split depending on the input data shape (projection angles or vectors)
            idx_arr = np.array(idx_sorted, dtype=int)
            if data.ndim == 3:
                splits.append(data[:, idx_arr, :])
            else:
                splits.append(data[idx_arr, :])
        return splits