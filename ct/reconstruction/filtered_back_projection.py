"""
Filtered Back Projection for CT Reconstruction.

Implements standard FBP reconstruction with various filter kernels.
"""

import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass
from enum import Enum


class ReconstructionKernel(Enum):
    """Standard CT reconstruction kernels."""
    SMOOTH = "smooth"           # B10, soft tissue
    STANDARD = "standard"       # B30, general purpose
    DETAIL = "detail"           # B50, bone algorithm
    SHARP = "sharp"             # B70, high resolution
    LUNG = "lung"               # B80, lung parenchyma
    ULTRA_SHARP = "ultra_sharp" # B90, ultra high resolution


@dataclass
class FilterParameters:
    """Filter kernel parameters."""

    kernel: ReconstructionKernel = ReconstructionKernel.STANDARD

    # Ramp filter cutoff (fraction of Nyquist)
    cutoff_frequency: float = 1.0

    # Noise reduction (0-1, 0=none, 1=maximum)
    smoothing: float = 0.0

    # Edge enhancement
    edge_enhancement: float = 0.0

    @classmethod
    def from_kernel(cls, kernel: ReconstructionKernel) -> 'FilterParameters':
        """Get default parameters for a kernel type."""
        params = {
            ReconstructionKernel.SMOOTH: cls(
                kernel=kernel, cutoff_frequency=0.5, smoothing=0.5
            ),
            ReconstructionKernel.STANDARD: cls(
                kernel=kernel, cutoff_frequency=0.8, smoothing=0.2
            ),
            ReconstructionKernel.DETAIL: cls(
                kernel=kernel, cutoff_frequency=0.9, smoothing=0.1
            ),
            ReconstructionKernel.SHARP: cls(
                kernel=kernel, cutoff_frequency=1.0, smoothing=0.0
            ),
            ReconstructionKernel.LUNG: cls(
                kernel=kernel, cutoff_frequency=1.0, smoothing=0.0, edge_enhancement=0.3
            ),
            ReconstructionKernel.ULTRA_SHARP: cls(
                kernel=kernel, cutoff_frequency=1.0, smoothing=0.0, edge_enhancement=0.5
            ),
        }
        return params.get(kernel, cls())


class FilteredBackProjection:
    """
    Filtered Back Projection CT reconstruction.
    """

    def __init__(self, n_pixels: int = 512,
                 pixel_size: float = 0.5,
                 filter_params: FilterParameters = None):
        """
        Initialize FBP reconstructor.

        Args:
            n_pixels: Image matrix size (square)
            pixel_size: Pixel size in mm
            filter_params: Filter parameters
        """
        self.n_pixels = n_pixels
        self.pixel_size = pixel_size
        self.filter_params = filter_params or FilterParameters()

        # Image grid
        self.fov = n_pixels * pixel_size  # Field of view in mm
        self._setup_geometry()

    def _setup_geometry(self):
        """Setup reconstruction geometry."""
        # Image coordinate grid
        coords = np.linspace(
            -self.fov / 2 + self.pixel_size / 2,
            self.fov / 2 - self.pixel_size / 2,
            self.n_pixels
        )
        self.x, self.y = np.meshgrid(coords, coords, indexing='ij')

    def generate_ramp_filter(self, n_samples: int,
                              filter_type: str = 'ram-lak') -> np.ndarray:
        """
        Generate ramp filter in frequency domain.

        Args:
            n_samples: Number of filter samples
            filter_type: Filter type ('ram-lak', 'shepp-logan', 'cosine', 'hamming')

        Returns:
            Filter array
        """
        # Frequency array
        freqs = np.fft.fftfreq(n_samples)
        nyquist = 0.5

        # Basic ramp filter |ω|
        ramp = np.abs(freqs)

        # Cutoff
        cutoff = self.filter_params.cutoff_frequency * nyquist
        ramp[np.abs(freqs) > cutoff] = 0

        if filter_type == 'ram-lak':
            # Pure ramp
            h = ramp

        elif filter_type == 'shepp-logan':
            # Shepp-Logan filter: ramp * sinc(f/2*cutoff)
            with np.errstate(divide='ignore', invalid='ignore'):
                sinc_term = np.sinc(freqs / (2 * cutoff))
            h = ramp * sinc_term

        elif filter_type == 'cosine':
            # Cosine filter: ramp * cos(π*f/2*cutoff)
            h = ramp * np.cos(np.pi * freqs / (2 * cutoff))

        elif filter_type == 'hamming':
            # Hamming window
            alpha = 0.54
            h = ramp * (alpha + (1 - alpha) * np.cos(2 * np.pi * freqs / cutoff))

        else:
            h = ramp

        # Apply smoothing
        if self.filter_params.smoothing > 0:
            sigma = self.filter_params.smoothing * cutoff / 4
            gaussian = np.exp(-freqs**2 / (2 * sigma**2))
            h *= gaussian

        return h

    def filter_projections(self, projections: np.ndarray,
                           filter_type: str = 'ram-lak') -> np.ndarray:
        """
        Apply ramp filter to projections.

        Args:
            projections: Sinogram data (n_views, n_detectors)
            filter_type: Filter type

        Returns:
            Filtered projections
        """
        n_views, n_detectors = projections.shape

        # Generate filter
        h = self.generate_ramp_filter(n_detectors, filter_type)

        # Filter each projection
        filtered = np.zeros_like(projections)
        for i in range(n_views):
            # FFT filtering
            proj_fft = np.fft.fft(projections[i])
            filtered_fft = proj_fft * h
            filtered[i] = np.real(np.fft.ifft(filtered_fft))

        return filtered

    def backproject(self, filtered_projections: np.ndarray,
                    angles: np.ndarray,
                    geometry: str = 'parallel') -> np.ndarray:
        """
        Perform backprojection.

        Args:
            filtered_projections: Filtered sinogram (n_views, n_detectors)
            angles: View angles in radians
            geometry: 'parallel' or 'fan'

        Returns:
            Reconstructed image
        """
        n_views, n_detectors = filtered_projections.shape
        image = np.zeros((self.n_pixels, self.n_pixels))

        # Detector positions (centered)
        detector_positions = np.linspace(
            -self.fov / 2, self.fov / 2, n_detectors
        )

        for i, theta in enumerate(angles):
            # Calculate projection coordinate for each pixel
            # t = x*cos(θ) + y*sin(θ)
            t = self.x * np.cos(theta) + self.y * np.sin(theta)

            # Interpolate projection values
            proj_interp = np.interp(
                t.flatten(),
                detector_positions,
                filtered_projections[i],
                left=0,
                right=0
            )
            image += proj_interp.reshape(self.n_pixels, self.n_pixels)

        # Normalize
        image *= np.pi / n_views

        return image

    def backproject_fan_beam(self, filtered_projections: np.ndarray,
                              angles: np.ndarray,
                              source_distance: float,
                              detector_distance: float) -> np.ndarray:
        """
        Fan-beam backprojection with distance weighting.

        Args:
            filtered_projections: Filtered projections
            angles: Source angles in radians
            source_distance: Source to isocenter distance (mm)
            detector_distance: Detector to isocenter distance (mm)

        Returns:
            Reconstructed image
        """
        n_views, n_detectors = filtered_projections.shape
        image = np.zeros((self.n_pixels, self.n_pixels))

        sdd = source_distance + detector_distance  # Source-detector distance

        # Detector positions on arc
        detector_angles = np.linspace(-0.45, 0.45, n_detectors)  # Approximate fan angle

        for i, beta in enumerate(angles):
            # Source position
            sx = source_distance * np.cos(beta)
            sy = source_distance * np.sin(beta)

            for j in range(self.n_pixels):
                for k in range(self.n_pixels):
                    # Pixel position
                    px = self.x[j, k]
                    py = self.y[j, k]

                    # Distance from source to pixel
                    dx = px - sx
                    dy = py - sy
                    dist_sq = dx**2 + dy**2

                    # Fan angle for this pixel
                    gamma = np.arctan2(
                        px * np.sin(beta) - py * np.cos(beta),
                        source_distance - px * np.cos(beta) - py * np.sin(beta)
                    )

                    # Interpolate projection
                    gamma_idx = np.interp(gamma, detector_angles,
                                          np.arange(n_detectors))
                    gamma_idx = int(np.clip(gamma_idx, 0, n_detectors - 1))

                    # Distance weighting
                    u = sdd * np.tan(gamma)
                    weight = source_distance**2 / (source_distance + u * np.sin(gamma))**2

                    image[j, k] += weight * filtered_projections[i, gamma_idx]

        # Normalize
        image *= 2 * np.pi / n_views

        return image

    def reconstruct(self, sinogram: np.ndarray,
                    angles: np.ndarray = None,
                    geometry: str = 'parallel',
                    **kwargs) -> np.ndarray:
        """
        Complete FBP reconstruction pipeline.

        Args:
            sinogram: Projection data (n_views, n_detectors)
            angles: View angles (generated if None)
            geometry: Beam geometry ('parallel' or 'fan')
            **kwargs: Additional geometry parameters for fan beam

        Returns:
            Reconstructed image in Hounsfield Units
        """
        n_views, n_detectors = sinogram.shape

        if angles is None:
            angles = np.linspace(0, np.pi, n_views, endpoint=False)

        # Filter projections
        filtered = self.filter_projections(sinogram)

        # Backproject
        if geometry == 'parallel':
            image = self.backproject(filtered, angles)
        else:
            source_dist = kwargs.get('source_distance', 570)
            detector_dist = kwargs.get('detector_distance', 470)
            image = self.backproject_fan_beam(
                filtered, angles, source_dist, detector_dist
            )

        # Convert to Hounsfield Units
        # HU = 1000 * (μ - μ_water) / μ_water
        # Assuming μ_water ≈ 0.02 mm⁻¹ at 70 keV
        mu_water = 0.02
        image_hu = 1000 * (image - mu_water) / mu_water

        return image_hu

    def get_spatial_resolution(self) -> Dict:
        """Estimate spatial resolution characteristics."""
        # MTF estimation based on filter parameters
        cutoff = self.filter_params.cutoff_frequency

        # Nyquist frequency
        nyquist = 0.5 / self.pixel_size  # lp/mm

        # Limiting resolution (50% MTF)
        limiting_resolution = cutoff * nyquist * 0.5

        return {
            'pixel_size_mm': self.pixel_size,
            'nyquist_frequency_lp_mm': nyquist,
            'cutoff_frequency_normalized': cutoff,
            'estimated_limiting_resolution_lp_mm': limiting_resolution,
            'kernel': self.filter_params.kernel.value,
        }
