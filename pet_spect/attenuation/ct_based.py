"""
CT-Based Attenuation Correction for PET and SPECT.

Implements conversion of CT Hounsfield Units to attenuation
coefficients at emission photon energies.
"""

import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass
from enum import Enum

from .correction import AttenuationMap, AttenuationCorrection


class ScalingMethod(Enum):
    """CT to μ-map conversion methods."""
    BILINEAR = "bilinear"       # Standard bilinear scaling
    HYBRID = "hybrid"           # Separate bone and soft tissue
    TRILINEAR = "trilinear"     # Three-segment scaling
    SEGMENTATION = "segmentation"  # Tissue segmentation based


@dataclass
class BilinearScaling:
    """
    Bilinear scaling parameters for CT-to-μ conversion.

    Different slopes below and above a threshold (typically 0 HU).
    """

    # Below threshold (air to water)
    slope_low: float = 0.0
    intercept_low: float = 0.0

    # Above threshold (water to bone)
    slope_high: float = 0.0
    intercept_high: float = 0.0

    # Threshold (typically 0 HU = water)
    threshold_hu: float = 0.0

    @classmethod
    def for_energy(cls, energy_keV: float) -> 'BilinearScaling':
        """
        Get bilinear scaling parameters for specific energy.

        Args:
            energy_keV: Photon energy in keV

        Returns:
            Configured BilinearScaling instance
        """
        if energy_keV == 511:  # PET
            return cls(
                slope_low=9.6e-5,      # (μ_water - μ_air) / (0 - (-1000))
                intercept_low=9.6e-5,   # μ at -1000 HU
                slope_high=5.1e-5,     # (μ_bone - μ_water) / (1000 - 0)
                intercept_high=0.096,   # μ_water at 0 HU
                threshold_hu=0.0,
            )
        elif energy_keV == 140:  # SPECT Tc-99m
            return cls(
                slope_low=1.55e-4,
                intercept_low=1.55e-4,
                slope_high=5.3e-5,
                intercept_high=0.155,
                threshold_hu=0.0,
            )
        else:
            # Interpolate/extrapolate for other energies
            # Simplified linear interpolation
            mu_water = 0.096 * (511 / energy_keV) ** 0.5
            return cls(
                slope_low=mu_water / 1000,
                intercept_low=mu_water / 1000,
                slope_high=mu_water * 0.5 / 1000,
                intercept_high=mu_water,
                threshold_hu=0.0,
            )

    def convert(self, hu: float) -> float:
        """
        Convert HU to attenuation coefficient.

        Args:
            hu: Hounsfield Unit value

        Returns:
            Linear attenuation coefficient in cm⁻¹
        """
        if hu <= self.threshold_hu:
            return self.slope_low * hu + self.intercept_low
        else:
            return self.slope_high * (hu - self.threshold_hu) + self.intercept_high

    def convert_array(self, hu_array: np.ndarray) -> np.ndarray:
        """
        Convert HU array to attenuation coefficients.

        Args:
            hu_array: Array of HU values

        Returns:
            Array of attenuation coefficients (cm⁻¹)
        """
        mu_array = np.where(
            hu_array <= self.threshold_hu,
            self.slope_low * hu_array + self.intercept_low,
            self.slope_high * (hu_array - self.threshold_hu) + self.intercept_high
        )

        # Ensure non-negative
        return np.maximum(mu_array, 0.0)


class CTBasedAC(AttenuationCorrection):
    """
    CT-based attenuation correction for PET/SPECT.

    Converts CT images to attenuation maps at emission photon energies.
    """

    def __init__(self, target_energy: float = 511.0,
                 ct_kvp: float = 120.0,
                 scaling_method: ScalingMethod = ScalingMethod.BILINEAR):
        """
        Initialize CT-based AC.

        Args:
            target_energy: Target photon energy in keV (511 for PET)
            ct_kvp: CT acquisition kVp (affects effective energy)
            scaling_method: HU to μ conversion method
        """
        super().__init__()
        self.target_energy = target_energy
        self.ct_kvp = ct_kvp
        self.scaling_method = scaling_method

        # Get scaling parameters
        self.scaling = BilinearScaling.for_energy(target_energy)

    def convert_ct_to_mu(self, ct_image: np.ndarray,
                         voxel_size: Tuple[float, float, float] = (2.0, 2.0, 2.0)
                         ) -> AttenuationMap:
        """
        Convert CT image (HU) to attenuation map.

        Args:
            ct_image: CT image in Hounsfield Units
            voxel_size: Voxel dimensions in mm

        Returns:
            AttenuationMap at target energy
        """
        if self.scaling_method == ScalingMethod.BILINEAR:
            mu_map = self.scaling.convert_array(ct_image)
        elif self.scaling_method == ScalingMethod.SEGMENTATION:
            mu_map = self._segmented_conversion(ct_image)
        else:
            mu_map = self.scaling.convert_array(ct_image)

        attenuation_map = AttenuationMap(
            mu_map=mu_map,
            voxel_size=voxel_size,
            energy_keV=self.target_energy,
        )

        self.attenuation_map = attenuation_map
        return attenuation_map

    def _segmented_conversion(self, ct_image: np.ndarray) -> np.ndarray:
        """
        Convert using tissue segmentation.

        Args:
            ct_image: CT image in HU

        Returns:
            Attenuation map
        """
        mu_map = np.zeros_like(ct_image, dtype=float)

        # Define tissue classes and their μ values at target energy
        if self.target_energy == 511:
            mu_values = {
                'air': 0.0001,
                'lung': 0.029,
                'fat': 0.085,
                'water': 0.096,
                'soft_tissue': 0.099,
                'bone': 0.172,
            }
        else:  # Scale for other energies
            scale = (511 / self.target_energy) ** 0.5
            mu_values = {
                'air': 0.0001,
                'lung': 0.029 * scale,
                'fat': 0.085 * scale,
                'water': 0.096 * scale,
                'soft_tissue': 0.099 * scale,
                'bone': 0.172 * scale,
            }

        # Segment based on HU thresholds
        mu_map[ct_image < -950] = mu_values['air']
        mu_map[(ct_image >= -950) & (ct_image < -700)] = mu_values['lung']
        mu_map[(ct_image >= -700) & (ct_image < -100)] = mu_values['fat']
        mu_map[(ct_image >= -100) & (ct_image < 100)] = mu_values['water']
        mu_map[(ct_image >= 100) & (ct_image < 300)] = mu_values['soft_tissue']
        mu_map[ct_image >= 300] = mu_values['bone']

        return mu_map

    def resample_ct_to_pet(self, ct_mu_map: np.ndarray,
                           ct_voxel_size: Tuple[float, float, float],
                           pet_matrix_size: Tuple[int, int, int],
                           pet_voxel_size: Tuple[float, float, float]
                           ) -> np.ndarray:
        """
        Resample CT-derived μ-map to PET resolution.

        Args:
            ct_mu_map: CT-derived attenuation map
            ct_voxel_size: CT voxel dimensions (mm)
            pet_matrix_size: Target PET matrix size
            pet_voxel_size: Target PET voxel dimensions (mm)

        Returns:
            Resampled μ-map at PET resolution
        """
        from scipy.ndimage import zoom

        # Calculate zoom factors
        ct_size = np.array(ct_mu_map.shape) * np.array(ct_voxel_size)
        pet_size = np.array(pet_matrix_size) * np.array(pet_voxel_size)

        # Zoom factors to go from CT to PET grid
        zoom_factors = np.array(pet_matrix_size) / np.array(ct_mu_map.shape)

        # Resample using trilinear interpolation
        resampled = zoom(ct_mu_map, zoom_factors, order=1)

        return resampled

    def handle_contrast_agent(self, ct_image: np.ndarray,
                               contrast_threshold: float = 200
                               ) -> np.ndarray:
        """
        Handle contrast-enhanced CT for AC.

        Contrast agents have different attenuation at CT vs PET energies.

        Args:
            ct_image: CT image in HU
            contrast_threshold: HU threshold for contrast detection

        Returns:
            Corrected CT image
        """
        # Identify contrast-enhanced regions
        contrast_mask = ct_image > contrast_threshold

        # Replace with soft tissue equivalent
        corrected = ct_image.copy()
        corrected[contrast_mask] = 50  # Soft tissue HU

        return corrected

    def truncation_correction(self, ct_image: np.ndarray,
                               truncation_value: float = -1000
                               ) -> np.ndarray:
        """
        Correct for CT truncation artifacts.

        Args:
            ct_image: Truncated CT image
            truncation_value: HU value indicating truncation

        Returns:
            Corrected CT image
        """
        # Identify truncated regions (often at edges with sharp cutoff)
        truncated_mask = ct_image <= truncation_value

        if not np.any(truncated_mask):
            return ct_image

        # Simple extension: fill with soft tissue equivalent
        corrected = ct_image.copy()
        corrected[truncated_mask] = 0  # Water equivalent

        return corrected

    def generate_acf_sinogram_from_ct(self, ct_image: np.ndarray,
                                        ct_voxel_size: Tuple[float, float, float],
                                        n_radial: int,
                                        n_angular: int,
                                        scanner_radius: float) -> np.ndarray:
        """
        Generate ACF sinogram directly from CT.

        Args:
            ct_image: CT image in HU
            ct_voxel_size: CT voxel size in mm
            n_radial: Number of radial bins
            n_angular: Number of angular bins
            scanner_radius: Scanner radius in mm

        Returns:
            ACF sinogram
        """
        # Convert CT to mu-map
        mu_map = self.convert_ct_to_mu(ct_image, ct_voxel_size)

        # Calculate ACF sinogram
        # For each LOR, integrate through mu-map
        return self.calculate_acf_sinogram(
            n_radial, n_angular, scanner_radius, plane_z=0.0
        )

    def get_conversion_table(self) -> Dict:
        """Get HU to μ conversion information."""
        # Sample conversion points
        hu_samples = [-1000, -500, 0, 500, 1000]
        mu_samples = [self.scaling.convert(hu) for hu in hu_samples]

        return {
            'target_energy_keV': self.target_energy,
            'ct_kvp': self.ct_kvp,
            'scaling_method': self.scaling_method.value,
            'conversion_samples': {
                hu: mu for hu, mu in zip(hu_samples, mu_samples)
            },
            'mu_water': self.scaling.convert(0),
            'mu_bone': self.scaling.convert(1000),
        }
