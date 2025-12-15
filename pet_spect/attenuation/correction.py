"""
Attenuation Correction for PET/SPECT Imaging.

Implements attenuation correction methods including
calculated, measured, and model-based approaches.
"""

import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass
from enum import Enum


class ACMethod(Enum):
    """Attenuation correction methods."""
    CALCULATED = "calculated"     # From transmission scan
    SEGMENTED = "segmented"       # Segmented attenuation map
    CT_BASED = "ct_based"         # From CT scan
    MR_BASED = "mr_based"         # From MR (PET-MRI)
    UNIFORM = "uniform"           # Uniform cylinder assumption


@dataclass
class AttenuationMap:
    """
    Attenuation coefficient map for PET/SPECT correction.
    """

    # 3D attenuation map (μ values at emission energy)
    mu_map: np.ndarray           # cm⁻¹

    # Geometry
    voxel_size: Tuple[float, float, float] = (2.0, 2.0, 2.0)  # mm
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Energy
    energy_keV: float = 511.0    # PET default

    @property
    def shape(self) -> Tuple[int, ...]:
        """Map dimensions."""
        return self.mu_map.shape

    def get_attenuation(self, position: Tuple[float, float, float]) -> float:
        """
        Get attenuation coefficient at position.

        Args:
            position: (x, y, z) position in mm

        Returns:
            Linear attenuation coefficient in cm⁻¹
        """
        # Convert position to voxel indices
        ix = int((position[0] - self.origin[0]) / self.voxel_size[0])
        iy = int((position[1] - self.origin[1]) / self.voxel_size[1])
        iz = int((position[2] - self.origin[2]) / self.voxel_size[2])

        if (0 <= ix < self.shape[0] and
            0 <= iy < self.shape[1] and
            0 <= iz < self.shape[2]):
            return self.mu_map[ix, iy, iz]
        return 0.0

    def line_integral(self, start: Tuple[float, float, float],
                      end: Tuple[float, float, float],
                      n_samples: int = 100) -> float:
        """
        Calculate line integral of attenuation along path.

        Args:
            start: Start point (x, y, z) in mm
            end: End point (x, y, z) in mm
            n_samples: Number of sample points

        Returns:
            Line integral (dimensionless)
        """
        start = np.array(start)
        end = np.array(end)

        # Sample points along line
        t = np.linspace(0, 1, n_samples)
        points = start[np.newaxis, :] + t[:, np.newaxis] * (end - start)[np.newaxis, :]

        # Sum attenuation (convert voxel size to cm)
        step_length = np.linalg.norm(end - start) / n_samples / 10  # mm to cm

        total = 0.0
        for point in points:
            mu = self.get_attenuation(tuple(point))
            total += mu * step_length

        return total


class AttenuationCorrection:
    """
    Attenuation correction processor for PET/SPECT.
    """

    def __init__(self, method: ACMethod = ACMethod.CT_BASED):
        """
        Initialize attenuation correction.

        Args:
            method: Correction method to use
        """
        self.method = method
        self.attenuation_map: Optional[AttenuationMap] = None

        # Standard attenuation coefficients at 511 keV (cm⁻¹)
        self.mu_water_511 = 0.096
        self.mu_bone_511 = 0.172
        self.mu_lung_511 = 0.029
        self.mu_air_511 = 0.0001

    def set_attenuation_map(self, mu_map: np.ndarray,
                            voxel_size: Tuple[float, float, float] = (2.0, 2.0, 2.0)):
        """
        Set the attenuation map.

        Args:
            mu_map: 3D array of attenuation coefficients (cm⁻¹)
            voxel_size: Voxel dimensions in mm
        """
        self.attenuation_map = AttenuationMap(
            mu_map=mu_map,
            voxel_size=voxel_size,
        )

    def calculate_acf(self, start: Tuple[float, float, float],
                      end: Tuple[float, float, float]) -> float:
        """
        Calculate Attenuation Correction Factor for a LOR.

        ACF = exp(∫μ dl) = 1/transmission

        Args:
            start: LOR start point in mm
            end: LOR end point in mm

        Returns:
            Attenuation correction factor (≥1)
        """
        if self.attenuation_map is None:
            return 1.0

        line_integral = self.attenuation_map.line_integral(start, end)
        return np.exp(line_integral)

    def correct_sinogram(self, sinogram: np.ndarray,
                         acf_sinogram: np.ndarray) -> np.ndarray:
        """
        Apply attenuation correction to sinogram.

        Args:
            sinogram: Uncorrected sinogram
            acf_sinogram: ACF for each sinogram bin

        Returns:
            Attenuation-corrected sinogram
        """
        return sinogram * acf_sinogram

    def calculate_acf_sinogram(self, n_radial: int, n_angular: int,
                               scanner_radius: float,
                               plane_z: float = 0.0) -> np.ndarray:
        """
        Calculate ACF for entire sinogram.

        Args:
            n_radial: Number of radial bins
            n_angular: Number of angular bins
            scanner_radius: Scanner radius in mm
            plane_z: Z position of imaging plane

        Returns:
            ACF sinogram
        """
        if self.attenuation_map is None:
            return np.ones((n_angular, n_radial))

        acf = np.zeros((n_angular, n_radial))

        # Radial positions
        s_max = scanner_radius * 0.8  # Limit to FOV
        s = np.linspace(-s_max, s_max, n_radial)

        # Angular positions
        phi = np.linspace(0, np.pi, n_angular, endpoint=False)

        for i, angle in enumerate(phi):
            for j, radial in enumerate(s):
                # Calculate LOR endpoints
                # Direction perpendicular to radial at angle
                cos_phi = np.cos(angle)
                sin_phi = np.sin(angle)

                # Point on LOR closest to center
                x_closest = radial * cos_phi
                y_closest = radial * sin_phi

                # LOR direction
                dx = -sin_phi
                dy = cos_phi

                # Endpoints at scanner ring
                t = np.sqrt(scanner_radius**2 - radial**2)

                start = (x_closest - t * dx, y_closest - t * dy, plane_z)
                end = (x_closest + t * dx, y_closest + t * dy, plane_z)

                acf[i, j] = self.calculate_acf(start, end)

        return acf

    def create_uniform_phantom_acf(self, phantom_radius: float,
                                    scanner_radius: float,
                                    n_radial: int,
                                    n_angular: int,
                                    mu: float = None) -> np.ndarray:
        """
        Calculate ACF for uniform cylindrical phantom.

        Analytical solution for cylinder.

        Args:
            phantom_radius: Phantom radius in mm
            scanner_radius: Scanner radius in mm
            n_radial: Number of radial bins
            n_angular: Number of angular bins
            mu: Attenuation coefficient (default: water at 511 keV)

        Returns:
            ACF sinogram
        """
        if mu is None:
            mu = self.mu_water_511

        acf = np.ones((n_angular, n_radial))

        s_max = scanner_radius * 0.8
        s = np.linspace(-s_max, s_max, n_radial)

        for j, radial in enumerate(s):
            if abs(radial) < phantom_radius:
                # Chord length through cylinder
                chord = 2 * np.sqrt(phantom_radius**2 - radial**2)
                # Convert mm to cm for attenuation
                line_integral = mu * chord / 10
                acf[:, j] = np.exp(line_integral)
            else:
                acf[:, j] = 1.0

        return acf

    def scatter_correction(self, emission_sino: np.ndarray,
                           scatter_estimate: np.ndarray,
                           scale_factor: float = 1.0) -> np.ndarray:
        """
        Apply scatter correction to emission data.

        Args:
            emission_sino: Emission sinogram
            scatter_estimate: Estimated scatter sinogram
            scale_factor: Scatter scaling factor

        Returns:
            Scatter-corrected sinogram
        """
        return emission_sino - scale_factor * scatter_estimate

    def estimate_scatter_sss(self, emission_sino: np.ndarray,
                              acf_sino: np.ndarray,
                              n_iterations: int = 3) -> np.ndarray:
        """
        Single Scatter Simulation (SSS) scatter estimation.

        Simplified implementation of scatter estimation.

        Args:
            emission_sino: Emission sinogram
            acf_sino: ACF sinogram
            n_iterations: Number of iterations

        Returns:
            Estimated scatter sinogram
        """
        # Simplified scatter estimation
        # Real SSS involves Monte Carlo simulation

        # Estimate as fraction of unscattered (increases with object size)
        scatter_fraction = 0.35  # Typical value

        # Scatter distribution (smoother than trues)
        from scipy.ndimage import gaussian_filter
        scatter = gaussian_filter(emission_sino, sigma=5) * scatter_fraction

        return scatter


class SPECTAttenuationCorrection(AttenuationCorrection):
    """
    Attenuation correction specific to SPECT imaging.

    Includes depth-dependent correction and Chang's method.
    """

    def __init__(self, method: ACMethod = ACMethod.CT_BASED,
                 photon_energy: float = 140.0):
        """
        Initialize SPECT attenuation correction.

        Args:
            method: Correction method
            photon_energy: Gamma photon energy in keV (e.g., 140 for Tc-99m)
        """
        super().__init__(method)
        self.photon_energy = photon_energy

        # Attenuation at Tc-99m energy (140 keV)
        self.mu_water = 0.155  # cm⁻¹

    def chang_correction(self, image: np.ndarray,
                         body_contour: np.ndarray,
                         mu: float = None) -> np.ndarray:
        """
        Apply Chang's first-order attenuation correction.

        Simple post-reconstruction correction assuming uniform attenuation.

        Args:
            image: Uncorrected SPECT image
            body_contour: Binary mask of body outline
            mu: Attenuation coefficient (default: water at photon energy)

        Returns:
            Attenuation-corrected image
        """
        if mu is None:
            mu = self.mu_water

        n_x, n_y = image.shape
        correction_factors = np.zeros_like(image)

        # For each pixel, calculate average attenuation from all angles
        center_x, center_y = n_x // 2, n_y // 2

        for i in range(n_x):
            for j in range(n_y):
                if body_contour[i, j]:
                    # Calculate average path length to edge
                    avg_path = self._average_path_to_edge(
                        i, j, body_contour, center_x, center_y
                    )
                    # Chang's correction factor
                    correction_factors[i, j] = 1.0 / np.exp(-mu * avg_path / 10)

        return image * correction_factors

    def _average_path_to_edge(self, x: int, y: int,
                              body_contour: np.ndarray,
                              center_x: int, center_y: int) -> float:
        """Calculate average path length from pixel to body edge."""
        n_angles = 60
        total_path = 0.0

        for i in range(n_angles):
            angle = 2 * np.pi * i / n_angles

            # Trace ray to edge
            dx = np.cos(angle)
            dy = np.sin(angle)

            path = 0.0
            xi, yi = float(x), float(y)

            while True:
                xi += dx
                yi += dy
                ix, iy = int(xi), int(yi)

                if not (0 <= ix < body_contour.shape[0] and
                       0 <= iy < body_contour.shape[1]):
                    break

                if not body_contour[ix, iy]:
                    break

                path += 1.0  # Pixel size

            total_path += path

        return total_path / n_angles
