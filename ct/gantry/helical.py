"""
Helical CT Scanner Implementation.

Implements helical (spiral) CT scanning with continuous
table motion and associated reconstruction considerations.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum

from .gantry_system import GantrySystem, GantryGeometry


@dataclass
class HelicalProtocol:
    """
    Helical scan protocol parameters.
    """

    # Basic parameters
    rotation_time: float = 0.5      # seconds
    pitch: float = 1.0              # table travel per rotation / beam width
    kVp: float = 120.0
    mA: float = 200.0

    # Coverage
    scan_length: float = 300.0      # mm
    start_position: float = 0.0     # mm

    # Dose modulation
    angular_modulation: bool = True
    z_modulation: bool = True

    # Reconstruction
    slice_thickness: float = 5.0     # mm
    slice_interval: float = 5.0      # mm
    kernel: str = "standard"


class HelicalScanner:
    """
    Helical (spiral) CT scanner system.
    """

    def __init__(self, gantry: GantrySystem = None,
                 detector_z_coverage: float = 40.0):
        """
        Initialize helical scanner.

        Args:
            gantry: Gantry system (creates default if None)
            detector_z_coverage: Detector coverage in z-direction (mm)
        """
        self.gantry = gantry or GantrySystem()
        self.detector_coverage = detector_z_coverage

        # Table parameters
        self.table_max_speed = 200.0  # mm/s
        self.table_min_speed = 1.0    # mm/s
        self.table_acceleration = 500.0  # mm/s²

        # Current state
        self._table_position = 0.0
        self._table_velocity = 0.0
        self._is_scanning = False

    def calculate_table_speed(self, pitch: float,
                              rotation_time: float) -> float:
        """
        Calculate table speed for given pitch.

        Args:
            pitch: Helical pitch
            rotation_time: Gantry rotation time in seconds

        Returns:
            Table speed in mm/s
        """
        # Table speed = pitch * beam_width / rotation_time
        table_speed = pitch * self.detector_coverage / rotation_time

        return table_speed

    def calculate_scan_time(self, protocol: HelicalProtocol) -> float:
        """
        Calculate total scan time for helical protocol.

        Args:
            protocol: Scan protocol parameters

        Returns:
            Total scan time in seconds
        """
        table_speed = self.calculate_table_speed(
            protocol.pitch, protocol.rotation_time
        )

        # Time to cover scan length
        scan_time = protocol.scan_length / table_speed

        # Add acceleration/deceleration time
        accel_time = table_speed / self.table_acceleration
        total_time = scan_time + 2 * accel_time

        return total_time

    def calculate_dose_length_product(self, protocol: HelicalProtocol,
                                       ctdi_vol: float) -> float:
        """
        Calculate Dose-Length Product (DLP).

        Args:
            protocol: Scan protocol
            ctdi_vol: CTDIvol in mGy

        Returns:
            DLP in mGy·cm
        """
        return ctdi_vol * protocol.scan_length / 10  # Convert mm to cm

    def generate_source_trajectory(self, protocol: HelicalProtocol
                                   ) -> np.ndarray:
        """
        Generate source trajectory for helical scan.

        Args:
            protocol: Scan protocol

        Returns:
            Array of shape (n_views, 4) with (x, y, z, angle) for each view
        """
        table_speed = self.calculate_table_speed(
            protocol.pitch, protocol.rotation_time
        )
        scan_time = self.calculate_scan_time(protocol)

        # Number of views
        n_views = int(scan_time / self.gantry.view_time)

        # Time array
        times = np.arange(n_views) * self.gantry.view_time

        # Gantry angles
        angles = times * 2 * np.pi / protocol.rotation_time

        # Table positions
        z_positions = protocol.start_position + times * table_speed

        # Source x, y positions
        x_positions = self.gantry.geometry.source_isocenter_distance * np.cos(angles)
        y_positions = self.gantry.geometry.source_isocenter_distance * np.sin(angles)

        trajectory = np.column_stack([x_positions, y_positions, z_positions, angles])

        return trajectory

    def z_interpolation(self, projections: np.ndarray,
                        source_z: np.ndarray,
                        target_z: float,
                        algorithm: str = '180LI') -> np.ndarray:
        """
        Perform z-interpolation for helical reconstruction.

        Args:
            projections: Raw projection data (n_views, n_rows, n_channels)
            source_z: Z position of source for each view
            target_z: Target reconstruction z position
            algorithm: Interpolation algorithm ('180LI' or '360LI')

        Returns:
            Interpolated projection data for target z
        """
        n_views = projections.shape[0]
        n_rows = projections.shape[1]
        n_channels = projections.shape[2]

        if algorithm == '180LI':
            # 180° Linear Interpolation
            # Use data from 180° conjugate rays
            interpolated = np.zeros((n_views // 2, n_rows, n_channels))

            for i in range(n_views // 2):
                # Direct ray
                z1 = source_z[i]
                p1 = projections[i]

                # Conjugate ray (180° opposite)
                j = (i + n_views // 2) % n_views
                z2 = source_z[j]
                p2 = projections[j]

                # Linear interpolation weight
                if z2 != z1:
                    w = (target_z - z1) / (z2 - z1)
                    w = np.clip(w, 0, 1)
                else:
                    w = 0.5

                interpolated[i] = (1 - w) * p1 + w * p2

        else:  # 360LI
            # 360° Linear Interpolation
            # Find nearest views before and after target z
            interpolated = np.zeros((n_views, n_rows, n_channels))

            for i in range(n_views):
                # Find views with same angle but different z
                angle = (i * 2 * np.pi / n_views) % (2 * np.pi)

                # Views at same angle
                same_angle_views = []
                for j in range(n_views):
                    j_angle = (j * 2 * np.pi / n_views) % (2 * np.pi)
                    if abs(j_angle - angle) < 0.01:  # Small tolerance
                        same_angle_views.append(j)

                # Interpolate
                if len(same_angle_views) >= 2:
                    z_vals = source_z[same_angle_views]
                    idx_below = np.argmax(z_vals[z_vals <= target_z]) if np.any(z_vals <= target_z) else 0
                    idx_above = np.argmin(z_vals[z_vals > target_z]) if np.any(z_vals > target_z) else -1

                    v1 = same_angle_views[idx_below]
                    v2 = same_angle_views[idx_above]

                    if source_z[v2] != source_z[v1]:
                        w = (target_z - source_z[v1]) / (source_z[v2] - source_z[v1])
                    else:
                        w = 0.5

                    interpolated[i] = (1 - w) * projections[v1] + w * projections[v2]
                else:
                    interpolated[i] = projections[i]

        return interpolated

    def cone_beam_weight(self, row: int, n_rows: int,
                         view_angle: float,
                         algorithm: str = 'parker') -> float:
        """
        Calculate cone-beam weighting for helical reconstruction.

        Args:
            row: Detector row index
            n_rows: Total number of rows
            view_angle: Current view angle
            algorithm: Weighting algorithm ('parker' or 'wang')

        Returns:
            Weight factor (0-1)
        """
        # Row-dependent cone angle
        cone_half = np.deg2rad(self.gantry.geometry.cone_angle / 2)
        row_angle = (row - n_rows / 2) / (n_rows / 2) * cone_half

        if algorithm == 'parker':
            # Parker-type weights for short-scan
            fan_half = np.deg2rad(self.gantry.geometry.fan_angle / 2)
            beta = view_angle % np.pi

            if beta < 2 * fan_half:
                weight = np.sin(np.pi * beta / (4 * fan_half)) ** 2
            elif beta < np.pi - 2 * fan_half:
                weight = 1.0
            else:
                weight = np.sin(np.pi * (np.pi - beta) / (4 * fan_half)) ** 2

        else:  # wang
            # Wang-type weights
            weight = 1.0

        # Cosine weighting for cone angle
        weight *= np.cos(row_angle)

        return weight

    def pitch_to_dose_factor(self, pitch: float) -> float:
        """
        Calculate dose factor relative to pitch=1.

        Args:
            pitch: Helical pitch

        Returns:
            Relative dose factor
        """
        # For helical: dose ∝ 1/pitch (inverse relationship)
        return 1.0 / pitch

    def overlap_factor(self, pitch: float) -> float:
        """
        Calculate data overlap factor for redundancy.

        Args:
            pitch: Helical pitch

        Returns:
            Overlap factor (>1 means redundant data)
        """
        # Pitch < 1 gives overlapping data
        return 1.0 / pitch

    def effective_slice_thickness(self, protocol: HelicalProtocol,
                                   reconstruction_kernel: str = 'standard'
                                   ) -> float:
        """
        Calculate effective slice thickness after reconstruction.

        Args:
            protocol: Scan protocol
            reconstruction_kernel: Reconstruction kernel

        Returns:
            Effective slice thickness in mm
        """
        # SSP (Slice Sensitivity Profile) width depends on:
        # - Detector row thickness
        # - Pitch
        # - Interpolation algorithm

        nominal_thickness = protocol.slice_thickness

        # Pitch effect on SSP
        if protocol.pitch < 1:
            # Overlapping: SSP slightly improved
            ssp_factor = 1.0
        elif protocol.pitch <= 2:
            # Non-overlapping: SSP broadened
            ssp_factor = 1.0 + 0.2 * (protocol.pitch - 1)
        else:
            ssp_factor = 1.2

        # Kernel effect
        kernel_factors = {
            'sharp': 0.9,
            'standard': 1.0,
            'smooth': 1.1,
        }
        kernel_factor = kernel_factors.get(reconstruction_kernel, 1.0)

        return nominal_thickness * ssp_factor * kernel_factor

    def get_protocol_summary(self, protocol: HelicalProtocol) -> Dict:
        """Get comprehensive protocol summary."""
        table_speed = self.calculate_table_speed(
            protocol.pitch, protocol.rotation_time
        )
        scan_time = self.calculate_scan_time(protocol)

        return {
            'rotation_time_s': protocol.rotation_time,
            'pitch': protocol.pitch,
            'table_speed_mm_s': table_speed,
            'scan_length_mm': protocol.scan_length,
            'scan_time_s': scan_time,
            'n_rotations': scan_time / protocol.rotation_time,
            'detector_coverage_mm': self.detector_coverage,
            'effective_slice_mm': self.effective_slice_thickness(protocol),
            'kVp': protocol.kVp,
            'mA': protocol.mA,
            'mAs_per_rotation': protocol.mA * protocol.rotation_time,
            'dose_factor': self.pitch_to_dose_factor(protocol.pitch),
            'data_overlap': self.overlap_factor(protocol.pitch),
        }
