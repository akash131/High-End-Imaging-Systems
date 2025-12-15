"""
PET-CT Hybrid System Integration.

Combines PET and CT scanners for combined anatomical-functional imaging.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum


class PETCTConfiguration(Enum):
    """PET-CT system configurations."""
    TANDEM = "tandem"           # PET and CT on same gantry
    SEQUENTIAL = "sequential"   # Separate gantries, shared table


@dataclass
class PETCTGeometry:
    """Geometry parameters for PET-CT system."""

    # CT subsystem
    ct_gantry_aperture: float = 700.0     # mm
    ct_fov: float = 500.0                 # mm
    ct_axial_coverage: float = 40.0       # mm per rotation

    # PET subsystem
    pet_ring_diameter: float = 820.0      # mm
    pet_axial_fov: float = 260.0          # mm
    pet_transaxial_fov: float = 700.0     # mm

    # System layout
    ct_to_pet_distance: float = 800.0     # mm (center to center)
    shared_table_length: float = 2000.0   # mm


class PETCTSystem:
    """
    Integrated PET-CT imaging system.

    Manages coordinated acquisition and data fusion between
    PET and CT subsystems.
    """

    def __init__(self, configuration: PETCTConfiguration = PETCTConfiguration.TANDEM,
                 geometry: PETCTGeometry = None):
        """
        Initialize PET-CT system.

        Args:
            configuration: System configuration
            geometry: Geometric parameters
        """
        self.configuration = configuration
        self.geometry = geometry or PETCTGeometry()

        # Table position tracking
        self._table_position = 0.0
        self._table_speed = 0.0

        # Acquisition state
        self._ct_acquired = False
        self._pet_acquiring = False

        # Calibration
        self._spatial_registration = np.eye(4)  # CT to PET transform

    def plan_acquisition(self, scan_length: float,
                         ct_protocol: Dict,
                         pet_duration_min: float) -> Dict:
        """
        Plan coordinated PET-CT acquisition.

        Args:
            scan_length: Total scan length in mm
            ct_protocol: CT acquisition parameters
            pet_duration_min: PET acquisition duration per bed

        Returns:
            Acquisition plan
        """
        # Calculate number of PET bed positions
        pet_overlap = 0.3  # 30% overlap between beds
        effective_bed = self.geometry.pet_axial_fov * (1 - pet_overlap)
        n_beds = int(np.ceil(scan_length / effective_bed))

        # CT scan time
        ct_rotation_time = ct_protocol.get('rotation_time', 0.5)
        ct_pitch = ct_protocol.get('pitch', 1.0)
        ct_table_speed = ct_pitch * self.geometry.ct_axial_coverage / ct_rotation_time
        ct_scan_time = scan_length / ct_table_speed

        # Total time
        pet_total_time = n_beds * pet_duration_min * 60  # seconds
        total_time = ct_scan_time + pet_total_time

        return {
            'scan_length_mm': scan_length,
            'n_pet_beds': n_beds,
            'pet_bed_overlap': pet_overlap,
            'ct_scan_time_s': ct_scan_time,
            'pet_scan_time_s': pet_total_time,
            'total_time_s': total_time,
            'total_time_min': total_time / 60,
            'bed_positions_mm': [i * effective_bed for i in range(n_beds)],
        }

    def acquire_ct(self, protocol: Dict) -> np.ndarray:
        """
        Perform CT acquisition.

        Args:
            protocol: CT protocol parameters

        Returns:
            CT image volume
        """
        # Placeholder - in practice would interface with CT subsystem
        self._ct_acquired = True

        # Return placeholder volume
        matrix_size = protocol.get('matrix_size', 512)
        n_slices = protocol.get('n_slices', 100)

        return np.zeros((matrix_size, matrix_size, n_slices))

    def acquire_pet_bed(self, bed_position: float,
                        duration_s: float) -> np.ndarray:
        """
        Acquire single PET bed position.

        Args:
            bed_position: Table position in mm
            duration_s: Acquisition duration in seconds

        Returns:
            PET sinogram for this bed
        """
        self._pet_acquiring = True
        self._table_position = bed_position

        # Placeholder sinogram
        n_radial = 256
        n_angular = 180
        n_planes = 47

        sinogram = np.zeros((n_planes, n_angular, n_radial))

        self._pet_acquiring = False
        return sinogram

    def register_ct_to_pet(self, ct_volume: np.ndarray,
                           pet_volume: np.ndarray,
                           method: str = "rigid") -> np.ndarray:
        """
        Register CT volume to PET coordinate space.

        Args:
            ct_volume: CT image volume
            pet_volume: PET image volume
            method: Registration method

        Returns:
            Registered CT volume
        """
        # Calculate transformation based on known geometry
        # For tandem systems, this is primarily a translation

        if self.configuration == PETCTConfiguration.TANDEM:
            # Known offset between CT and PET centers
            offset_mm = self.geometry.ct_to_pet_distance

            # Create transformation matrix
            transform = np.eye(4)
            transform[2, 3] = offset_mm  # Z-axis offset

            self._spatial_registration = transform

        # Apply transformation (simplified - nearest neighbor)
        registered = self._apply_transform(ct_volume, self._spatial_registration)

        return registered

    def _apply_transform(self, volume: np.ndarray,
                         transform: np.ndarray) -> np.ndarray:
        """Apply spatial transformation to volume."""
        # Simplified - in practice would use proper interpolation
        return volume

    def generate_ac_from_ct(self, ct_hu: np.ndarray,
                            ct_voxel_size: Tuple[float, float, float]
                            ) -> np.ndarray:
        """
        Generate PET attenuation map from CT.

        Args:
            ct_hu: CT image in Hounsfield Units
            ct_voxel_size: CT voxel dimensions in mm

        Returns:
            Attenuation map at 511 keV
        """
        # Bilinear scaling for CT to mu conversion
        mu_map = np.zeros_like(ct_hu, dtype=float)

        # Below 0 HU (air to water)
        mask_low = ct_hu <= 0
        mu_map[mask_low] = 9.6e-5 * ct_hu[mask_low] + 9.6e-5

        # Above 0 HU (water to bone)
        mask_high = ct_hu > 0
        mu_map[mask_high] = 5.1e-5 * ct_hu[mask_high] + 0.096

        # Ensure non-negative
        mu_map = np.maximum(mu_map, 0)

        return mu_map

    def fuse_images(self, pet_volume: np.ndarray,
                    ct_volume: np.ndarray,
                    fusion_method: str = "overlay") -> np.ndarray:
        """
        Fuse PET and CT images for display.

        Args:
            pet_volume: PET image volume
            ct_volume: CT image volume
            fusion_method: Fusion method ('overlay', 'checkerboard', 'blend')

        Returns:
            Fused image volume (RGB)
        """
        # Normalize volumes
        pet_norm = (pet_volume - pet_volume.min()) / (pet_volume.max() - pet_volume.min() + 1e-10)
        ct_norm = (ct_volume - ct_volume.min()) / (ct_volume.max() - ct_volume.min() + 1e-10)

        # Create RGB fusion
        if fusion_method == "overlay":
            # PET in hot colormap over grayscale CT
            fused = np.zeros((*pet_volume.shape, 3))
            fused[..., 0] = ct_norm * 0.3 + pet_norm * 0.7  # Red = PET
            fused[..., 1] = ct_norm * 0.5 + pet_norm * 0.2  # Green
            fused[..., 2] = ct_norm * 0.7                    # Blue = CT

        elif fusion_method == "blend":
            # Simple alpha blending
            alpha = 0.5
            fused = np.zeros((*pet_volume.shape, 3))
            fused[..., :] = (alpha * pet_norm[..., np.newaxis] +
                            (1-alpha) * ct_norm[..., np.newaxis])

        else:
            # Default to grayscale average
            fused = np.zeros((*pet_volume.shape, 3))
            avg = (pet_norm + ct_norm) / 2
            fused[..., 0] = avg
            fused[..., 1] = avg
            fused[..., 2] = avg

        return np.clip(fused, 0, 1)

    def calculate_suv(self, pet_counts: np.ndarray,
                      injected_dose_mbq: float,
                      patient_weight_kg: float,
                      calibration_factor: float) -> np.ndarray:
        """
        Calculate Standardized Uptake Value (SUV) image.

        SUV = (tissue concentration) / (injected dose / body weight)

        Args:
            pet_counts: PET image in counts
            injected_dose_mbq: Injected activity in MBq
            patient_weight_kg: Patient weight in kg
            calibration_factor: Count to activity calibration

        Returns:
            SUV image
        """
        # Convert counts to activity concentration (Bq/mL)
        activity_concentration = pet_counts * calibration_factor

        # Injected dose in Bq
        injected_dose_bq = injected_dose_mbq * 1e6

        # SUV calculation
        suv = activity_concentration / (injected_dose_bq / (patient_weight_kg * 1000))

        return suv

    def get_specifications(self) -> Dict:
        """Get system specifications."""
        return {
            'configuration': self.configuration.value,
            'ct_gantry_aperture_mm': self.geometry.ct_gantry_aperture,
            'ct_fov_mm': self.geometry.ct_fov,
            'pet_ring_diameter_mm': self.geometry.pet_ring_diameter,
            'pet_axial_fov_mm': self.geometry.pet_axial_fov,
            'ct_to_pet_distance_mm': self.geometry.ct_to_pet_distance,
            'ct_acquired': self._ct_acquired,
            'spatial_registration_available': True,
        }
