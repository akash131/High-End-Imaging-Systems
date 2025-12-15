"""
CT Dose Optimization Systems.

Implements automatic exposure control, tube current modulation,
and dose-image quality optimization.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum


class DoseModulationType(Enum):
    """Types of dose modulation."""
    FIXED = "fixed"                      # No modulation
    ANGULAR = "angular"                  # x-y plane modulation (AP vs lateral)
    LONGITUDINAL = "longitudinal"        # z-axis modulation
    COMBINED = "combined"                # Both angular and longitudinal
    ORGAN_BASED = "organ_based"          # Organ-specific dose reduction


@dataclass
class PatientModel:
    """Simplified patient attenuation model."""

    # Elliptical cross-section
    ap_diameter: float = 250.0    # mm (anterior-posterior)
    lateral_diameter: float = 350.0  # mm (left-right)

    # Attenuation properties
    mean_attenuation: float = 0.02  # mm⁻¹ (water equivalent)

    # Z-axis profile (relative thickness)
    z_profile: Optional[np.ndarray] = None

    def transmission(self, angle: float, z_position: float = 0) -> float:
        """
        Calculate X-ray transmission at given angle.

        Args:
            angle: Projection angle in radians (0 = AP)
            z_position: Z position (normalized -1 to 1)

        Returns:
            Transmission fraction (0-1)
        """
        # Path length through ellipse
        a = self.lateral_diameter / 2
        b = self.ap_diameter / 2

        # Path length at angle θ
        # For ellipse: L(θ) ∝ 1/√((cos²θ/a²) + (sin²θ/b²))
        denom = np.sqrt((np.cos(angle)**2 / a**2) + (np.sin(angle)**2 / b**2))
        path_length = 2 / denom if denom > 0 else 2 * max(a, b)

        # Z-dependent scaling
        if self.z_profile is not None:
            z_idx = int((z_position + 1) / 2 * len(self.z_profile))
            z_idx = np.clip(z_idx, 0, len(self.z_profile) - 1)
            path_length *= self.z_profile[z_idx]

        return np.exp(-self.mean_attenuation * path_length)


class DoseOptimizer:
    """
    Automatic dose optimization for CT scanning.
    """

    def __init__(self, modulation_type: DoseModulationType = DoseModulationType.COMBINED,
                 target_noise_hu: float = 15.0):
        """
        Initialize dose optimizer.

        Args:
            modulation_type: Type of tube current modulation
            target_noise_hu: Target image noise in Hounsfield Units
        """
        self.modulation_type = modulation_type
        self.target_noise = target_noise_hu

        # Reference parameters (at reference patient size)
        self.reference_mas = 200.0
        self.reference_diameter = 300.0  # mm

        # Modulation limits
        self.min_ma_fraction = 0.2  # Minimum mA as fraction of max
        self.max_ma_fraction = 1.0

        # Noise-dose relationship: noise ∝ 1/√(mAs)
        self._noise_dose_exponent = -0.5

    def calculate_size_factor(self, patient_diameter: float) -> float:
        """
        Calculate dose adjustment factor based on patient size.

        Args:
            patient_diameter: Effective patient diameter in mm

        Returns:
            mAs multiplication factor
        """
        # Exponential relationship: mAs ∝ exp(k * diameter)
        # Typical k ≈ 0.01 for soft tissue
        k = 0.01
        return np.exp(k * (patient_diameter - self.reference_diameter))

    def calculate_angular_modulation(self, patient: PatientModel,
                                      n_angles: int = 360) -> np.ndarray:
        """
        Calculate tube current modulation for angular variation.

        Args:
            patient: Patient attenuation model
            n_angles: Number of angular positions

        Returns:
            Array of mA multipliers for each angle
        """
        angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
        modulation = np.zeros(n_angles)

        for i, angle in enumerate(angles):
            # Transmission at this angle
            trans = patient.transmission(angle)

            # mA inversely proportional to log(transmission) squared
            # to maintain constant noise
            if trans > 0:
                path_equiv = -np.log(trans)
                modulation[i] = path_equiv**2
            else:
                modulation[i] = 1.0

        # Normalize to mean of 1
        modulation /= np.mean(modulation)

        # Apply limits
        modulation = np.clip(modulation, self.min_ma_fraction, self.max_ma_fraction)

        return modulation

    def calculate_z_modulation(self, scout_attenuation: np.ndarray) -> np.ndarray:
        """
        Calculate longitudinal (z-axis) tube current modulation.

        Args:
            scout_attenuation: Attenuation values from scout scan

        Returns:
            Array of mA multipliers for each z position
        """
        # mA proportional to attenuation squared (to maintain noise)
        modulation = scout_attenuation**2

        # Normalize
        modulation /= np.mean(modulation)

        # Apply limits
        modulation = np.clip(modulation, self.min_ma_fraction, self.max_ma_fraction)

        return modulation

    def optimize_exposure(self, patient: PatientModel,
                          scan_range: float,
                          n_slices: int,
                          target_quality: str = "standard") -> Dict:
        """
        Calculate optimal exposure parameters.

        Args:
            patient: Patient model
            scan_range: Scan length in mm
            n_slices: Number of slices
            target_quality: Quality setting ('low_dose', 'standard', 'high_quality')

        Returns:
            Dictionary with optimized parameters
        """
        # Quality presets
        quality_factors = {
            'low_dose': 0.5,
            'standard': 1.0,
            'high_quality': 1.5,
        }
        q_factor = quality_factors.get(target_quality, 1.0)

        # Size-based adjustment
        mean_diameter = (patient.ap_diameter + patient.lateral_diameter) / 2
        size_factor = self.calculate_size_factor(mean_diameter)

        # Base mAs
        base_mas = self.reference_mas * size_factor * q_factor

        # Calculate modulation curves
        result = {
            'base_mAs': base_mas,
            'size_factor': size_factor,
            'quality_factor': q_factor,
        }

        if self.modulation_type in [DoseModulationType.ANGULAR, DoseModulationType.COMBINED]:
            angular_mod = self.calculate_angular_modulation(patient)
            result['angular_modulation'] = angular_mod
            result['angular_range'] = (np.min(angular_mod), np.max(angular_mod))

        if self.modulation_type in [DoseModulationType.LONGITUDINAL, DoseModulationType.COMBINED]:
            # Generate z profile from patient model
            z_positions = np.linspace(-1, 1, n_slices)
            z_attenuation = np.array([
                -np.log(patient.transmission(0, z)) for z in z_positions
            ])
            z_mod = self.calculate_z_modulation(z_attenuation)
            result['z_modulation'] = z_mod
            result['z_range'] = (np.min(z_mod), np.max(z_mod))

        # Calculate effective mAs
        if self.modulation_type == DoseModulationType.COMBINED:
            # Combined effect
            mean_angular = np.mean(result['angular_modulation'])
            mean_z = np.mean(result['z_modulation'])
            result['effective_mAs'] = base_mas * mean_angular * mean_z
        elif self.modulation_type == DoseModulationType.ANGULAR:
            result['effective_mAs'] = base_mas * np.mean(result['angular_modulation'])
        elif self.modulation_type == DoseModulationType.LONGITUDINAL:
            result['effective_mAs'] = base_mas * np.mean(result['z_modulation'])
        else:
            result['effective_mAs'] = base_mas

        # Estimate dose reduction
        result['dose_reduction_percent'] = (1 - result['effective_mAs'] / base_mas) * 100

        return result

    def estimate_noise(self, mAs: float, patient_diameter: float) -> float:
        """
        Estimate image noise for given exposure and patient size.

        Args:
            mAs: Tube current-time product
            patient_diameter: Patient diameter in mm

        Returns:
            Estimated noise standard deviation in HU
        """
        # Reference noise at reference mAs and size
        reference_noise = self.target_noise

        # mAs effect: noise ∝ 1/√mAs
        mas_factor = np.sqrt(self.reference_mas / mAs)

        # Size effect: noise ∝ exp(k * d)
        k = 0.005
        size_factor = np.exp(k * (patient_diameter - self.reference_diameter))

        return reference_noise * mas_factor * size_factor

    def calculate_organ_based_modulation(self, organ_positions: Dict[str, float],
                                          scan_range: float) -> np.ndarray:
        """
        Calculate organ-based dose reduction (e.g., breast, thyroid, eyes).

        Args:
            organ_positions: Dictionary of organ name to z-position
            scan_range: Total scan range in mm

        Returns:
            Z-modulation array with reduced dose at sensitive organs
        """
        n_positions = 100
        z = np.linspace(0, scan_range, n_positions)
        modulation = np.ones(n_positions)

        # Organ sensitivity factors (dose reduction)
        organ_sensitivity = {
            'breast': 0.6,    # 40% dose reduction
            'thyroid': 0.5,   # 50% dose reduction
            'eyes': 0.4,      # 60% dose reduction
            'gonads': 0.3,    # 70% dose reduction
        }

        # Width of dose reduction zone (mm)
        reduction_width = 50.0

        for organ, z_pos in organ_positions.items():
            if organ in organ_sensitivity:
                factor = organ_sensitivity[organ]
                # Gaussian reduction profile
                gaussian = np.exp(-((z - z_pos) / reduction_width)**2)
                modulation *= (1 - (1 - factor) * gaussian)

        return modulation
