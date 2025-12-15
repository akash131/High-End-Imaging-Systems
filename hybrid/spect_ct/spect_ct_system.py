"""
SPECT-CT Hybrid System Integration.

Combines gamma camera SPECT with CT for quantitative imaging.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum


class CollimatorType(Enum):
    """SPECT collimator types."""
    LEHR = "lehr"           # Low Energy High Resolution
    LEGP = "legp"           # Low Energy General Purpose
    LEHS = "lehs"           # Low Energy High Sensitivity
    MEHR = "mehr"           # Medium Energy
    HEGP = "hegp"           # High Energy General Purpose


@dataclass
class GammaCameraConfiguration:
    """Gamma camera detector configuration."""

    # Detector geometry
    crystal_size: Tuple[float, float] = (540, 400)  # mm
    crystal_thickness: float = 9.5                   # mm (NaI:Tl)
    n_pmts: int = 59                                 # Hexagonal array

    # Collimator
    collimator_type: CollimatorType = CollimatorType.LEHR
    hole_diameter: float = 1.5                       # mm
    hole_length: float = 35.0                        # mm
    septal_thickness: float = 0.2                    # mm

    # Performance
    intrinsic_resolution: float = 3.5                # mm FWHM
    energy_resolution: float = 9.5                   # % at 140 keV
    system_resolution_10cm: float = 7.5              # mm FWHM at 10cm


@dataclass
class SPECTCTGeometry:
    """Geometry for SPECT-CT system."""

    # SPECT
    detector_radius_min: float = 200.0      # mm (closest approach)
    detector_radius_max: float = 400.0      # mm (body contouring)
    n_detectors: int = 2                     # Dual-head
    detector_angle_offset: float = 90.0      # degrees (for cardiac)

    # CT
    ct_gantry_aperture: float = 700.0       # mm
    ct_fov: float = 500.0                   # mm

    # System
    spect_to_ct_distance: float = 600.0     # mm


class SPECTCTSystem:
    """
    Integrated SPECT-CT imaging system.
    """

    def __init__(self, camera_config: GammaCameraConfiguration = None,
                 geometry: SPECTCTGeometry = None):
        """
        Initialize SPECT-CT system.

        Args:
            camera_config: Gamma camera configuration
            geometry: System geometry
        """
        self.camera = camera_config or GammaCameraConfiguration()
        self.geometry = geometry or SPECTCTGeometry()

        # Acquisition parameters
        self.current_isotope = "Tc99m"
        self.photopeak_energy = 140.5  # keV
        self.energy_window = (126, 154)  # keV (±10%)

        # Calibration
        self._sensitivity_map: Optional[np.ndarray] = None
        self._uniformity_correction: Optional[np.ndarray] = None

    def configure_acquisition(self, isotope: str = "Tc99m",
                               n_projections: int = 120,
                               time_per_projection: float = 20.0,
                               rotation_arc: float = 360.0) -> Dict:
        """
        Configure SPECT acquisition.

        Args:
            isotope: Radioisotope name
            n_projections: Number of angular projections
            time_per_projection: Seconds per projection
            rotation_arc: Total rotation in degrees

        Returns:
            Acquisition configuration
        """
        # Set isotope parameters
        isotope_params = {
            "Tc99m": {"energy": 140.5, "window": 0.20},
            "I123": {"energy": 159.0, "window": 0.20},
            "In111": {"energy": 171.0, "window": 0.20},
            "Tl201": {"energy": 70.8, "window": 0.25},
        }

        params = isotope_params.get(isotope, isotope_params["Tc99m"])
        self.current_isotope = isotope
        self.photopeak_energy = params["energy"]

        window_width = params["energy"] * params["window"]
        self.energy_window = (
            params["energy"] - window_width / 2,
            params["energy"] + window_width / 2
        )

        # Calculate angular step
        angular_step = rotation_arc / n_projections

        # Total acquisition time
        total_time = n_projections * time_per_projection

        return {
            'isotope': isotope,
            'photopeak_keV': self.photopeak_energy,
            'energy_window_keV': self.energy_window,
            'n_projections': n_projections,
            'angular_step_deg': angular_step,
            'time_per_projection_s': time_per_projection,
            'total_time_min': total_time / 60,
            'rotation_arc_deg': rotation_arc,
        }

    def calculate_sensitivity(self, collimator: CollimatorType = None) -> float:
        """
        Calculate system sensitivity for given collimator.

        Args:
            collimator: Collimator type (uses configured if None)

        Returns:
            Sensitivity in cps/MBq
        """
        if collimator is None:
            collimator = self.camera.collimator_type

        # Geometric sensitivity depends on collimator
        d = self.camera.hole_diameter / 10  # Convert to cm
        l = self.camera.hole_length / 10
        t = self.camera.septal_thickness / 10

        # Parallel hole sensitivity
        # g ≈ (d / (l + t))² × K
        # K depends on hole pattern (hexagonal ~0.26)
        k = 0.26

        geometric_sensitivity = k * (d / (l + t))**2

        # Intrinsic efficiency (~90% for NaI at 140 keV)
        intrinsic_efficiency = 0.90

        # Convert to practical units (cps/MBq)
        # Assuming 1 cm² detector and solid angle
        base_sensitivity = geometric_sensitivity * intrinsic_efficiency * 1e6 / (4 * np.pi)

        # Scale by detector area
        detector_area = self.camera.crystal_size[0] * self.camera.crystal_size[1] / 100  # cm²
        sensitivity = base_sensitivity * detector_area / 1000  # cps/MBq

        return sensitivity

    def calculate_resolution(self, source_distance: float) -> Dict:
        """
        Calculate system resolution at given distance.

        Args:
            source_distance: Source-to-collimator distance in mm

        Returns:
            Resolution components
        """
        # Geometric resolution
        r_g = self.camera.hole_diameter * (
            self.camera.hole_length + source_distance
        ) / self.camera.hole_length

        # Intrinsic resolution
        r_i = self.camera.intrinsic_resolution

        # System resolution (quadrature sum)
        r_sys = np.sqrt(r_g**2 + r_i**2)

        return {
            'geometric_mm': r_g,
            'intrinsic_mm': r_i,
            'system_mm': r_sys,
            'source_distance_mm': source_distance,
        }

    def apply_ct_attenuation_correction(self, spect_projections: np.ndarray,
                                          ct_image: np.ndarray,
                                          ct_voxel_size: Tuple[float, float, float]
                                          ) -> np.ndarray:
        """
        Apply CT-based attenuation correction to SPECT.

        Args:
            spect_projections: SPECT projection data
            ct_image: CT image in HU
            ct_voxel_size: CT voxel dimensions

        Returns:
            Attenuation-corrected SPECT projections
        """
        # Convert CT to μ-map at SPECT energy
        mu_map = self._convert_ct_to_mu(ct_image)

        # Calculate attenuation correction factors
        acf = self._calculate_spect_acf(mu_map, ct_voxel_size, spect_projections.shape)

        # Apply correction
        corrected = spect_projections * acf

        return corrected

    def _convert_ct_to_mu(self, ct_hu: np.ndarray) -> np.ndarray:
        """Convert CT HU to μ at SPECT photopeak energy."""
        # Bilinear scaling for Tc-99m (140 keV)
        mu_water = 0.155  # cm⁻¹ at 140 keV

        mu_map = np.zeros_like(ct_hu, dtype=float)

        # Soft tissue
        soft_mask = ct_hu <= 0
        mu_map[soft_mask] = mu_water * (ct_hu[soft_mask] + 1000) / 1000

        # Bone
        bone_mask = ct_hu > 0
        mu_map[bone_mask] = mu_water + 0.5 * mu_water * ct_hu[bone_mask] / 1000

        return np.maximum(mu_map, 0)

    def _calculate_spect_acf(self, mu_map: np.ndarray,
                              voxel_size: Tuple[float, float, float],
                              proj_shape: Tuple[int, ...]) -> np.ndarray:
        """Calculate SPECT attenuation correction factors."""
        # Simplified - would integrate along each projection ray
        acf = np.ones(proj_shape)
        return acf

    def scatter_correction_tew(self, photopeak_proj: np.ndarray,
                               scatter_proj: np.ndarray,
                               k: float = 0.5) -> np.ndarray:
        """
        Triple Energy Window scatter correction.

        Args:
            photopeak_proj: Photopeak window projections
            scatter_proj: Scatter window projections
            k: Scatter fraction estimate

        Returns:
            Scatter-corrected projections
        """
        return photopeak_proj - k * scatter_proj

    def reconstruct_osem(self, projections: np.ndarray,
                         n_iterations: int = 4,
                         n_subsets: int = 8) -> np.ndarray:
        """
        OSEM reconstruction for SPECT.

        Args:
            projections: Projection data
            n_iterations: Number of iterations
            n_subsets: Number of subsets

        Returns:
            Reconstructed image
        """
        # Determine matrix size from projections
        n_angular, n_axial, n_transaxial = projections.shape
        matrix_size = n_transaxial

        # Initialize
        image = np.ones((matrix_size, matrix_size, n_axial)) * 0.01

        # Subset indices
        angles_per_subset = n_angular // n_subsets

        for iteration in range(n_iterations):
            for subset in range(n_subsets):
                # Get subset angles
                start_angle = subset * angles_per_subset
                end_angle = start_angle + angles_per_subset

                subset_proj = projections[start_angle:end_angle, :, :]

                # Forward project
                forward = self._forward_project(image, n_angular // n_subsets)

                # Calculate ratio
                ratio = subset_proj / (forward + 1e-10)

                # Backproject ratio
                backproj = self._backproject(ratio, n_angular // n_subsets)

                # Calculate sensitivity
                sensitivity = self._calculate_sensitivity_image(n_angular // n_subsets)

                # Update
                image *= backproj / (sensitivity + 1e-10)
                image = np.maximum(image, 0)

        return image

    def _forward_project(self, image: np.ndarray, n_angles: int) -> np.ndarray:
        """Forward project image to projections."""
        return np.sum(image, axis=0)[np.newaxis, :, :].repeat(n_angles, axis=0)

    def _backproject(self, projections: np.ndarray, n_angles: int) -> np.ndarray:
        """Backproject projections to image space."""
        matrix_size = projections.shape[2]
        return np.sum(projections, axis=0)[np.newaxis, :, :].repeat(matrix_size, axis=0).transpose(2, 0, 1)

    def _calculate_sensitivity_image(self, n_angles: int) -> np.ndarray:
        """Calculate sensitivity image for normalization."""
        return np.ones((64, 64, 64)) * n_angles

    def quantify_activity(self, reconstructed: np.ndarray,
                          calibration_factor: float,
                          decay_correction: float = 1.0) -> np.ndarray:
        """
        Convert reconstructed counts to activity concentration.

        Args:
            reconstructed: Reconstructed image in counts
            calibration_factor: cpm/kBq calibration
            decay_correction: Decay correction factor

        Returns:
            Activity concentration in kBq/mL
        """
        activity = reconstructed / calibration_factor * decay_correction
        return activity

    def get_specifications(self) -> Dict:
        """Get system specifications."""
        return {
            'n_detectors': self.geometry.n_detectors,
            'crystal_size_mm': self.camera.crystal_size,
            'crystal_thickness_mm': self.camera.crystal_thickness,
            'collimator': self.camera.collimator_type.value,
            'intrinsic_resolution_mm': self.camera.intrinsic_resolution,
            'energy_resolution_percent': self.camera.energy_resolution,
            'detector_radius_range_mm': (
                self.geometry.detector_radius_min,
                self.geometry.detector_radius_max
            ),
            'ct_gantry_aperture_mm': self.geometry.ct_gantry_aperture,
            'sensitivity_cps_MBq': self.calculate_sensitivity(),
            'current_isotope': self.current_isotope,
        }
