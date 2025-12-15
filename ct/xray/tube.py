"""
X-ray Tube Design for CT Scanners.

Implements X-ray tube modeling including spectrum generation,
focal spot characteristics, and thermal management.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass, field
from enum import Enum


class AnodeType(Enum):
    """X-ray tube anode materials."""
    TUNGSTEN = "tungsten"
    MOLYBDENUM = "molybdenum"
    RHODIUM = "rhodium"
    TUNGSTEN_RHENIUM = "tungsten_rhenium"


class FocalSpotMode(Enum):
    """Focal spot size modes."""
    SMALL = "small"
    LARGE = "large"
    ULTRA_HIGH_RES = "ultra_high_res"


@dataclass
class FocalSpot:
    """
    X-ray tube focal spot characteristics.
    """

    width: float = 0.7        # mm (IEC specification)
    length: float = 0.8       # mm
    mode: FocalSpotMode = FocalSpotMode.LARGE

    # Actual dimensions (may differ from nominal)
    actual_width: float = field(default=None)
    actual_length: float = field(default=None)

    # Power loading capacity
    max_power_density: float = 100.0  # W/mm²

    def __post_init__(self):
        if self.actual_width is None:
            self.actual_width = self.width * 1.1  # Typically slightly larger
        if self.actual_length is None:
            self.actual_length = self.length * 1.1

    @property
    def area(self) -> float:
        """Focal spot area in mm²."""
        return self.actual_width * self.actual_length

    @property
    def max_power(self) -> float:
        """Maximum power handling capacity in kW."""
        return self.max_power_density * self.area / 1000

    def resolution_limit(self, magnification: float = 1.5) -> float:
        """
        Calculate geometric resolution limit.

        Args:
            magnification: Geometric magnification factor

        Returns:
            Resolution limit in mm
        """
        # Geometric unsharpness = focal_spot_size * (M-1)
        effective_size = np.sqrt(self.actual_width * self.actual_length)
        return effective_size * (magnification - 1)


@dataclass
class AnodeProperties:
    """Physical properties of anode material."""

    material: AnodeType = AnodeType.TUNGSTEN

    # Thermal properties
    melting_point: float = 3695  # K (tungsten)
    thermal_conductivity: float = 174  # W/m/K
    specific_heat: float = 134  # J/kg/K
    density: float = 19300  # kg/m³

    # X-ray production
    atomic_number: float = 74  # Z for tungsten
    k_edge_energy: float = 69.5  # keV

    # Characteristic x-ray lines (keV)
    k_alpha: float = 59.3
    k_beta: float = 67.2

    @classmethod
    def for_material(cls, material: AnodeType) -> 'AnodeProperties':
        """Get properties for specific anode material."""
        if material == AnodeType.TUNGSTEN:
            return cls(
                material=material,
                melting_point=3695,
                atomic_number=74,
                k_edge_energy=69.5,
                k_alpha=59.3,
                k_beta=67.2,
            )
        elif material == AnodeType.MOLYBDENUM:
            return cls(
                material=material,
                melting_point=2896,
                thermal_conductivity=139,
                atomic_number=42,
                k_edge_energy=20.0,
                k_alpha=17.5,
                k_beta=19.6,
            )
        else:
            return cls(material=material)


class XRayTube:
    """
    X-ray tube for CT scanner.

    Models spectrum generation, thermal management, and tube aging.
    """

    def __init__(self, max_kVp: float = 140,
                 max_mA: float = 800,
                 anode_type: AnodeType = AnodeType.TUNGSTEN,
                 anode_angle: float = 7.0):
        """
        Initialize X-ray tube.

        Args:
            max_kVp: Maximum tube voltage in kV
            max_mA: Maximum tube current in mA
            anode_type: Anode material
            anode_angle: Anode angle in degrees
        """
        self.max_kVp = max_kVp
        self.max_mA = max_mA
        self.anode_type = anode_type
        self.anode_angle = anode_angle

        # Anode properties
        self.anode = AnodeProperties.for_material(anode_type)

        # Focal spots
        self.focal_spots = {
            FocalSpotMode.SMALL: FocalSpot(width=0.5, length=0.6, mode=FocalSpotMode.SMALL),
            FocalSpotMode.LARGE: FocalSpot(width=1.0, length=1.2, mode=FocalSpotMode.LARGE),
        }
        self.current_focal_spot = FocalSpotMode.LARGE

        # Thermal management
        self.heat_capacity = 6.0e6  # J (MHU equivalent)
        self.max_heat_capacity = 8.0e6  # J
        self.cooling_rate = 1.5e6  # J/min
        self.current_heat = 0.0

        # Filtration
        self.inherent_filtration = 2.5  # mm Al equivalent
        self.added_filtration = 0.0  # mm Al

        # Tube age (affects output)
        self.total_exposure_mAs = 0.0

    def generate_spectrum(self, kVp: float,
                          filtration_mm_Al: Optional[float] = None
                          ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate X-ray spectrum using Tucker-Barnes model.

        Args:
            kVp: Tube voltage in kV
            filtration_mm_Al: Total filtration (uses tube filtration if None)

        Returns:
            Tuple of (energy_keV, intensity) arrays
        """
        if filtration_mm_Al is None:
            filtration_mm_Al = self.inherent_filtration + self.added_filtration

        # Energy array (1 keV bins)
        energies = np.arange(1, kVp + 1, 1.0)

        # Bremsstrahlung spectrum (Kramers approximation with modifications)
        # I(E) ∝ Z * (E_max - E)
        intensity = self.anode.atomic_number * np.maximum(0, kVp - energies)

        # Apply Birch-Marshall correction for thick target
        # Accounts for electron penetration and self-absorption
        intensity *= (energies / kVp) ** 0.2

        # Add characteristic radiation (simplified)
        if kVp > self.anode.k_edge_energy:
            # K-alpha line
            k_alpha_idx = int(self.anode.k_alpha)
            if k_alpha_idx < len(intensity):
                intensity[k_alpha_idx] += intensity[k_alpha_idx] * 0.8

            # K-beta line
            k_beta_idx = int(self.anode.k_beta)
            if k_beta_idx < len(intensity):
                intensity[k_beta_idx] += intensity[k_beta_idx] * 0.3

        # Apply filtration
        mu_Al = self._al_attenuation(energies)
        intensity *= np.exp(-mu_Al * filtration_mm_Al / 10)

        # Apply heel effect (simplified)
        heel_factor = 1.0 - 0.1 * np.exp(-energies / 30)
        intensity *= heel_factor

        # Normalize
        intensity /= np.max(intensity)

        return energies, intensity

    def _al_attenuation(self, energies: np.ndarray) -> np.ndarray:
        """
        Calculate aluminum mass attenuation coefficient.

        Args:
            energies: Energy values in keV

        Returns:
            Attenuation coefficients in cm⁻¹
        """
        # Simplified attenuation model for aluminum
        # μ/ρ ≈ 0.2 * (30/E)^2.5 + 0.03 cm²/g
        rho_Al = 2.7  # g/cm³

        mu_per_rho = 0.2 * (30 / np.maximum(energies, 1)) ** 2.5 + 0.03
        return mu_per_rho * rho_Al

    def mean_energy(self, kVp: float) -> float:
        """Calculate mean photon energy of spectrum."""
        energies, intensity = self.generate_spectrum(kVp)
        return np.sum(energies * intensity) / np.sum(intensity)

    def effective_energy(self, kVp: float) -> float:
        """
        Calculate effective energy (penetrating equivalent).

        Returns energy of monoenergetic beam with same HVL.
        """
        # Approximate: effective ≈ 0.4 * kVp for clinical CT
        return 0.4 * kVp + 5  # keV

    def output_intensity(self, kVp: float, mA: float,
                         exposure_time: float) -> float:
        """
        Calculate X-ray output intensity.

        Args:
            kVp: Tube voltage
            mA: Tube current
            exposure_time: Exposure time in seconds

        Returns:
            Output in mR (approximate)
        """
        # Simplified output model
        # Output ∝ kVp² * mAs / d²
        mAs = mA * exposure_time
        output_constant = 0.01  # mR/mAs at 1m, typical

        return output_constant * (kVp / 70) ** 2 * mAs

    def heat_generation(self, kVp: float, mA: float,
                        exposure_time: float) -> float:
        """
        Calculate heat generated during exposure.

        Args:
            kVp: Tube voltage
            mA: Tube current
            exposure_time: Exposure time in seconds

        Returns:
            Heat in Joules
        """
        # Power = kV * mA (approximately, accounting for efficiency)
        efficiency = 0.01  # ~1% X-ray production efficiency
        power_kW = kVp * mA / 1000
        heat_power = power_kW * (1 - efficiency) * 1000  # Watts

        return heat_power * exposure_time

    def can_expose(self, kVp: float, mA: float,
                   exposure_time: float) -> Tuple[bool, str]:
        """
        Check if exposure is within tube limits.

        Args:
            kVp: Tube voltage
            mA: Tube current
            exposure_time: Exposure time in seconds

        Returns:
            Tuple of (can_expose, reason)
        """
        # Check voltage limit
        if kVp > self.max_kVp:
            return False, f"kVp ({kVp}) exceeds maximum ({self.max_kVp})"

        # Check current limit
        if mA > self.max_mA:
            return False, f"mA ({mA}) exceeds maximum ({self.max_mA})"

        # Check focal spot power loading
        power_kW = kVp * mA / 1000
        focal_spot = self.focal_spots[self.current_focal_spot]
        if power_kW > focal_spot.max_power:
            return False, f"Power ({power_kW:.1f} kW) exceeds focal spot limit ({focal_spot.max_power:.1f} kW)"

        # Check heat capacity
        heat = self.heat_generation(kVp, mA, exposure_time)
        if self.current_heat + heat > self.max_heat_capacity:
            return False, f"Heat capacity exceeded ({(self.current_heat + heat)/1e6:.1f} MJ)"

        return True, "Exposure within limits"

    def execute_exposure(self, kVp: float, mA: float,
                         exposure_time: float) -> Dict:
        """
        Execute an exposure (updates tube state).

        Args:
            kVp: Tube voltage
            mA: Tube current
            exposure_time: Exposure time in seconds

        Returns:
            Exposure result dictionary
        """
        can_expose, reason = self.can_expose(kVp, mA, exposure_time)

        if not can_expose:
            return {'success': False, 'reason': reason}

        # Calculate exposure parameters
        heat = self.heat_generation(kVp, mA, exposure_time)
        output = self.output_intensity(kVp, mA, exposure_time)
        mAs = mA * exposure_time

        # Update tube state
        self.current_heat += heat
        self.total_exposure_mAs += mAs

        return {
            'success': True,
            'kVp': kVp,
            'mA': mA,
            'exposure_time_ms': exposure_time * 1000,
            'mAs': mAs,
            'heat_generated_J': heat,
            'current_heat_J': self.current_heat,
            'heat_percent': self.current_heat / self.max_heat_capacity * 100,
            'output_mR': output,
            'mean_energy_keV': self.mean_energy(kVp),
        }

    def cool(self, time_seconds: float):
        """
        Simulate tube cooling.

        Args:
            time_seconds: Cooling duration in seconds
        """
        cooling = self.cooling_rate * time_seconds / 60
        self.current_heat = max(0, self.current_heat - cooling)

    def get_status(self) -> Dict:
        """Get tube status."""
        return {
            'max_kVp': self.max_kVp,
            'max_mA': self.max_mA,
            'anode_type': self.anode_type.value,
            'anode_angle_deg': self.anode_angle,
            'current_focal_spot': self.current_focal_spot.value,
            'current_heat_MJ': self.current_heat / 1e6,
            'heat_capacity_MJ': self.max_heat_capacity / 1e6,
            'heat_percent': self.current_heat / self.max_heat_capacity * 100,
            'cooling_rate_MJ_min': self.cooling_rate / 1e6,
            'total_exposure_mAs': self.total_exposure_mAs,
            'filtration_mm_Al': self.inherent_filtration + self.added_filtration,
        }
