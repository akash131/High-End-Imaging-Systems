"""
CT-Based Corrections for PET in PET-CT Systems.

Implements attenuation correction, scatter correction,
and other CT-derived corrections.
"""

import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass


class CTBasedPETCorrection:
    """
    CT-based corrections for PET imaging.
    """

    def __init__(self, ct_kvp: float = 120.0):
        """
        Initialize CT-based correction.

        Args:
            ct_kvp: CT tube voltage in kVp
        """
        self.ct_kvp = ct_kvp

        # Scaling parameters for CT HU to 511 keV μ
        self._setup_scaling()

    def _setup_scaling(self):
        """Setup HU to μ scaling parameters."""
        # Bilinear scaling thresholds and slopes
        # Adjusted based on CT kVp

        if self.ct_kvp <= 80:
            self.slope_soft = 9.2e-5
            self.slope_bone = 5.5e-5
        elif self.ct_kvp <= 120:
            self.slope_soft = 9.6e-5
            self.slope_bone = 5.1e-5
        else:
            self.slope_soft = 10.0e-5
            self.slope_bone = 4.8e-5

        self.mu_water_511 = 0.096  # cm⁻¹

    def convert_hu_to_mu(self, ct_hu: np.ndarray) -> np.ndarray:
        """
        Convert CT Hounsfield Units to 511 keV attenuation.

        Args:
            ct_hu: CT image in HU

        Returns:
            Attenuation map in cm⁻¹
        """
        mu_map = np.zeros_like(ct_hu, dtype=float)

        # Soft tissue region (HU ≤ 0)
        soft_mask = ct_hu <= 0
        mu_map[soft_mask] = self.slope_soft * (ct_hu[soft_mask] + 1000)

        # Bone region (HU > 0)
        bone_mask = ct_hu > 0
        mu_map[bone_mask] = self.mu_water_511 + self.slope_bone * ct_hu[bone_mask]

        return np.maximum(mu_map, 0)

    def calculate_acf_sinogram(self, mu_map: np.ndarray,
                                voxel_size: Tuple[float, float, float],
                                pet_geometry: Dict) -> np.ndarray:
        """
        Calculate attenuation correction factors for PET sinogram.

        Args:
            mu_map: 3D attenuation map
            voxel_size: Voxel size in mm
            pet_geometry: PET scanner geometry parameters

        Returns:
            ACF sinogram
        """
        n_radial = pet_geometry.get('n_radial_bins', 256)
        n_angular = pet_geometry.get('n_angular_bins', 180)
        n_planes = pet_geometry.get('n_planes', 47)
        ring_radius = pet_geometry.get('ring_radius_mm', 400)

        acf_sino = np.zeros((n_planes, n_angular, n_radial))

        # FOV calculation
        fov = pet_geometry.get('fov_mm', 600)
        s = np.linspace(-fov/2, fov/2, n_radial)
        phi = np.linspace(0, np.pi, n_angular, endpoint=False)

        for plane in range(n_planes):
            z = (plane - n_planes/2) * voxel_size[2]

            for i, angle in enumerate(phi):
                for j, radial in enumerate(s):
                    # Calculate line integral through mu_map
                    acf_sino[plane, i, j] = self._calculate_lor_acf(
                        mu_map, voxel_size, angle, radial, z, ring_radius
                    )

        return acf_sino

    def _calculate_lor_acf(self, mu_map: np.ndarray,
                           voxel_size: Tuple[float, float, float],
                           angle: float, radial: float, z: float,
                           ring_radius: float) -> float:
        """Calculate ACF for single LOR."""
        # LOR endpoints
        cos_phi = np.cos(angle)
        sin_phi = np.sin(angle)

        # Point closest to center
        x_center = radial * cos_phi
        y_center = radial * sin_phi

        # Direction along LOR
        dx = -sin_phi
        dy = cos_phi

        # Endpoints at ring
        t = np.sqrt(max(0, ring_radius**2 - radial**2))

        # Sample points along LOR
        n_samples = 100
        line_integral = 0.0

        for s in np.linspace(-t, t, n_samples):
            x = x_center + s * dx
            y = y_center + s * dy

            # Convert to voxel indices
            ix = int((x + mu_map.shape[0] * voxel_size[0] / 2) / voxel_size[0])
            iy = int((y + mu_map.shape[1] * voxel_size[1] / 2) / voxel_size[1])
            iz = int((z + mu_map.shape[2] * voxel_size[2] / 2) / voxel_size[2])

            if (0 <= ix < mu_map.shape[0] and
                0 <= iy < mu_map.shape[1] and
                0 <= iz < mu_map.shape[2]):
                line_integral += mu_map[ix, iy, iz]

        # Convert to ACF
        step_size = 2 * t / n_samples / 10  # Convert mm to cm
        return np.exp(line_integral * step_size)

    def scatter_estimation(self, pet_emission: np.ndarray,
                           mu_map: np.ndarray,
                           activity_map: np.ndarray = None) -> np.ndarray:
        """
        Estimate scatter using Single Scatter Simulation.

        Args:
            pet_emission: Emission sinogram
            mu_map: Attenuation map
            activity_map: Initial activity estimate (optional)

        Returns:
            Estimated scatter sinogram
        """
        # Simplified scatter estimation
        # Full SSS would trace scatter paths through μ-map

        # Scatter is typically 30-40% in 3D PET
        scatter_fraction = 0.35

        # Scatter is smoother than trues
        from scipy.ndimage import gaussian_filter

        # Smooth emission data as scatter estimate
        scatter = gaussian_filter(pet_emission, sigma=5)

        # Scale to expected scatter fraction
        scatter *= scatter_fraction / np.mean(scatter) * np.mean(pet_emission)

        return scatter

    def truncation_completion(self, ct_image: np.ndarray,
                               truncation_value: float = -1000) -> np.ndarray:
        """
        Complete truncated CT for AC.

        Args:
            ct_image: CT image with possible truncation
            truncation_value: HU value indicating truncation

        Returns:
            Completed CT image
        """
        # Detect truncation (usually at edges)
        truncated = ct_image <= truncation_value

        if not np.any(truncated):
            return ct_image

        # Simple completion: extend with water-equivalent
        completed = ct_image.copy()
        completed[truncated] = 0  # Water HU

        return completed

    def metal_artifact_reduction(self, ct_image: np.ndarray,
                                  threshold_hu: float = 3000) -> np.ndarray:
        """
        Reduce metal artifact impact on AC.

        Args:
            ct_image: CT image with potential metal artifacts
            threshold_hu: HU threshold for metal detection

        Returns:
            Corrected CT image
        """
        # Identify metal regions
        metal_mask = ct_image > threshold_hu

        if not np.any(metal_mask):
            return ct_image

        # Replace metal with surrounding tissue (simplified)
        from scipy.ndimage import binary_dilation, median_filter

        # Dilate mask slightly
        dilated_mask = binary_dilation(metal_mask, iterations=3)

        # Replace with median of surrounding
        corrected = ct_image.copy()
        median_values = median_filter(ct_image, size=5)
        corrected[dilated_mask] = median_values[dilated_mask]

        return corrected

    def respiratory_motion_correction(self, ct_phases: List[np.ndarray],
                                        pet_gates: List[np.ndarray]) -> Dict:
        """
        Respiratory motion correction using 4D CT.

        Args:
            ct_phases: List of CT images at different respiratory phases
            pet_gates: List of PET sinograms at different gates

        Returns:
            Motion-corrected data
        """
        n_phases = len(ct_phases)

        # Calculate deformation fields between phases
        deformation_fields = []
        reference_phase = n_phases // 2  # Mid-exhale as reference

        for i in range(n_phases):
            if i != reference_phase:
                # Calculate deformation (simplified - would use registration)
                field = np.zeros((*ct_phases[0].shape, 3))
                deformation_fields.append(field)
            else:
                deformation_fields.append(None)

        return {
            'n_phases': n_phases,
            'reference_phase': reference_phase,
            'deformation_fields': deformation_fields,
            'motion_corrected_ct': ct_phases[reference_phase],
        }
