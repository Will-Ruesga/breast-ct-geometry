import numpy as np

def poisson_noise(projections: np.ndarray, photon_count: float, scale: float) -> np.ndarray:
    """
    Add Poisson noise to a sinogram (projection data).
    First, Scaling down by `scale` so the line integrals p are small enough
    For each pixel value p (a line integral of attenuation), we model the
    raw photon counts N as:
        N ~ Poisson(photon_count * exp(-p))

    The noisy sinogram value is then computed as:
        p_noisy = -log(N / photon_count)

    This preserves the correct Poisson statistics of the measurement
    Lastly, Scaling back up by `scale`

    Args:
        projections (np.ndarray): Clean sinogram values (line integrals)
        photon_count (float): Incident photon count per detector pixel (I0)
        scale (float): Scaling factor to adjust the range of projections

    Returns:
        np.ndarray: Noisy sinogram of the same shape as `projections`
    """

    p_small = projections / scale

    lam = photon_count * np.exp(-p_small)
    noisy_counts = np.random.poisson(lam)
    noisy_counts = np.clip(noisy_counts, 1, None)

    p_small_noisy = -np.log(noisy_counts / photon_count)

    return p_small_noisy * scale


def transmittance(sinogram):
    return np.mean(np.exp(-sinogram)[sinogram > 0])


def absorption(sinogram):
    return 1 - transmittance(sinogram)