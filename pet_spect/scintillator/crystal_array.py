"""
Scintillator Crystal Array Design for PET and SPECT.

Implements scintillation crystal modeling including light output,
timing characteristics, and energy resolution.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum


class CrystalMaterial(Enum):
    """Scintillator crystal materials for nuclear medicine."""
    LSO = "lso"           # Lu2SiO5:Ce (Lutetium Oxyorthosilicate)
    LYSO = "lyso"         # Lu1.8Y0.2SiO5:Ce (Lutetium-Yttrium Oxyorthosilicate)
    BGO = "bgo"           # Bi4Ge3O12 (Bismuth Germanate)
    NAI = "nai"           # NaI:Tl (Sodium Iodide) - SPECT
    LABR3 = "labr3"       # LaBr3:Ce (Lanthanum Bromide)
    GSO = "gso"           # Gd2SiO5:Ce (Gadolinium Oxyorthosilicate)
    GAGG = "gagg"         # Gd3Al2Ga3O12:Ce


@dataclass
class CrystalProperties:
    """Physical and optical properties of scintillator crystal."""

    material: CrystalMaterial = CrystalMaterial.LYSO

    # Physical properties
    density: float = 7.1          # g/cm³
    effective_z: float = 66.0     # Effective atomic number
    attenuation_coeff_511: float = 0.87  # cm⁻¹ at 511 keV

    # Light output
    light_yield: float = 32000    # photons/MeV
    emission_wavelength: float = 420  # nm (peak)
    refractive_index: float = 1.82

    # Timing
    decay_time: float = 40e-9     # s (primary decay constant)
    rise_time: float = 0.5e-9     # s

    # Energy resolution (% FWHM at 511 keV)
    intrinsic_resolution: float = 10.0

    # Hygroscopic
    hygroscopic: bool = False

    @classmethod
    def for_material(cls, material: CrystalMaterial) -> 'CrystalProperties':
        """Get properties for specific crystal material."""
        properties = {
            CrystalMaterial.LYSO: cls(
                material=material,
                density=7.1,
                effective_z=66,
                attenuation_coeff_511=0.87,
                light_yield=32000,
                emission_wavelength=420,
                decay_time=40e-9,
                intrinsic_resolution=10.0,
            ),
            CrystalMaterial.LSO: cls(
                material=material,
                density=7.4,
                effective_z=66,
                attenuation_coeff_511=0.87,
                light_yield=30000,
                emission_wavelength=420,
                decay_time=40e-9,
                intrinsic_resolution=10.0,
            ),
            CrystalMaterial.BGO: cls(
                material=material,
                density=7.13,
                effective_z=74,
                attenuation_coeff_511=0.96,
                light_yield=9000,
                emission_wavelength=480,
                decay_time=300e-9,
                intrinsic_resolution=15.0,
            ),
            CrystalMaterial.NAI: cls(
                material=material,
                density=3.67,
                effective_z=51,
                attenuation_coeff_511=0.34,
                light_yield=38000,
                emission_wavelength=415,
                decay_time=230e-9,
                intrinsic_resolution=7.0,
                hygroscopic=True,
            ),
            CrystalMaterial.LABR3: cls(
                material=material,
                density=5.08,
                effective_z=47,
                attenuation_coeff_511=0.47,
                light_yield=63000,
                emission_wavelength=380,
                decay_time=16e-9,
                intrinsic_resolution=3.0,
                hygroscopic=True,
            ),
            CrystalMaterial.GAGG: cls(
                material=material,
                density=6.63,
                effective_z=54,
                attenuation_coeff_511=0.68,
                light_yield=46000,
                emission_wavelength=520,
                decay_time=90e-9,
                intrinsic_resolution=5.5,
            ),
        }
        return properties.get(material, cls())

    def detection_efficiency(self, thickness_cm: float, energy_keV: float = 511) -> float:
        """
        Calculate detection efficiency for given crystal thickness.

        Args:
            thickness_cm: Crystal thickness in cm
            energy_keV: Photon energy in keV

        Returns:
            Detection efficiency (0-1)
        """
        # Energy-dependent attenuation (simplified)
        if energy_keV == 511:
            mu = self.attenuation_coeff_511
        else:
            # Approximate scaling
            mu = self.attenuation_coeff_511 * (511 / energy_keV) ** 2

        return 1 - np.exp(-mu * thickness_cm)


class ScintillatorArray:
    """
    Scintillator crystal array for PET or SPECT detector.
    """

    def __init__(self, material: CrystalMaterial = CrystalMaterial.LYSO,
                 n_crystals_x: int = 13,
                 n_crystals_y: int = 13,
                 crystal_size: Tuple[float, float, float] = (4.0, 4.0, 20.0)):
        """
        Initialize scintillator array.

        Args:
            material: Crystal material
            n_crystals_x: Number of crystals in x direction
            n_crystals_y: Number of crystals in y direction
            crystal_size: Crystal dimensions (x, y, z) in mm
        """
        self.material = material
        self.n_crystals_x = n_crystals_x
        self.n_crystals_y = n_crystals_y
        self.crystal_size = crystal_size

        self.properties = CrystalProperties.for_material(material)

        # Array geometry
        self.pitch_x = crystal_size[0] + 0.1  # 0.1mm gap
        self.pitch_y = crystal_size[1] + 0.1

        # Light sharing configuration
        self.light_guide_thickness = 2.0  # mm
        self.reflector_type = "esr"  # Enhanced specular reflector

    @property
    def array_size(self) -> Tuple[float, float]:
        """Total array size in mm (x, y)."""
        return (
            self.n_crystals_x * self.pitch_x,
            self.n_crystals_y * self.pitch_y
        )

    @property
    def total_crystals(self) -> int:
        """Total number of crystals in array."""
        return self.n_crystals_x * self.n_crystals_y

    @property
    def detection_efficiency(self) -> float:
        """Detection efficiency at 511 keV."""
        return self.properties.detection_efficiency(self.crystal_size[2] / 10)

    def crystal_position(self, crystal_idx: int) -> Tuple[float, float]:
        """
        Get center position of crystal by index.

        Args:
            crystal_idx: Crystal index (0 to total_crystals-1)

        Returns:
            (x, y) position in mm relative to array center
        """
        ix = crystal_idx % self.n_crystals_x
        iy = crystal_idx // self.n_crystals_x

        x = (ix - (self.n_crystals_x - 1) / 2) * self.pitch_x
        y = (iy - (self.n_crystals_y - 1) / 2) * self.pitch_y

        return x, y

    def simulate_gamma_interaction(self, position: Tuple[float, float, float],
                                    energy_keV: float = 511) -> Dict:
        """
        Simulate gamma photon interaction in crystal array.

        Args:
            position: Interaction position (x, y, z) in mm
            energy_keV: Photon energy in keV

        Returns:
            Dictionary with interaction results
        """
        x, y, z = position

        # Find crystal index
        ix = int((x / self.pitch_x) + (self.n_crystals_x - 1) / 2 + 0.5)
        iy = int((y / self.pitch_y) + (self.n_crystals_y - 1) / 2 + 0.5)

        # Check bounds
        if 0 <= ix < self.n_crystals_x and 0 <= iy < self.n_crystals_y:
            crystal_idx = iy * self.n_crystals_x + ix
            in_crystal = True
        else:
            crystal_idx = -1
            in_crystal = False

        # Calculate light output
        if in_crystal:
            # Light yield with energy proportionality
            mean_photons = self.properties.light_yield * energy_keV / 1000

            # Add fluctuations (Poisson + intrinsic resolution)
            intrinsic_var = (self.properties.intrinsic_resolution / 100 *
                            mean_photons / 2.355) ** 2
            total_var = mean_photons + intrinsic_var
            photons = max(0, np.random.normal(mean_photons, np.sqrt(total_var)))

            # Depth-dependent light collection (DOI effect)
            depth = z / self.crystal_size[2]
            light_collection = 0.8 + 0.2 * (1 - depth)  # Better collection at top
            photons *= light_collection
        else:
            photons = 0

        return {
            'position': position,
            'energy_keV': energy_keV,
            'crystal_index': crystal_idx,
            'in_crystal': in_crystal,
            'light_photons': photons,
            'detected': in_crystal and photons > 0,
        }

    def light_sharing_pattern(self, crystal_idx: int) -> np.ndarray:
        """
        Calculate light sharing pattern for Anger-logic positioning.

        Args:
            crystal_idx: Source crystal index

        Returns:
            2D array of light fractions for each crystal
        """
        pattern = np.zeros((self.n_crystals_x, self.n_crystals_y))

        cx, cy = self.crystal_position(crystal_idx)
        ix_source = crystal_idx % self.n_crystals_x
        iy_source = crystal_idx // self.n_crystals_x

        # Gaussian light spread
        sigma = self.light_guide_thickness / 2  # mm

        for ix in range(self.n_crystals_x):
            for iy in range(self.n_crystals_y):
                x, y = self.crystal_position(iy * self.n_crystals_x + ix)
                distance = np.sqrt((x - cx)**2 + (y - cy)**2)
                pattern[ix, iy] = np.exp(-distance**2 / (2 * sigma**2))

        # Normalize
        pattern /= np.sum(pattern)

        return pattern

    def energy_resolution(self, energy_keV: float = 511) -> float:
        """
        Calculate energy resolution at given energy.

        Resolution scales as 1/√E

        Args:
            energy_keV: Photon energy

        Returns:
            Energy resolution (% FWHM)
        """
        # Scale intrinsic resolution from 511 keV
        return self.properties.intrinsic_resolution * np.sqrt(511 / energy_keV)

    def timing_resolution(self) -> float:
        """
        Calculate coincidence timing resolution.

        Returns:
            Timing resolution FWHM in picoseconds
        """
        # Simplified model: timing ∝ decay_time / √(light_yield)
        # Reference: LYSO with ~32000 photons gives ~200ps

        reference_lyso_resolution = 200e-12  # 200 ps for LYSO
        reference_light = 32000
        reference_decay = 40e-9

        # Scale by light yield and decay time
        light_factor = np.sqrt(reference_light / self.properties.light_yield)
        decay_factor = np.sqrt(self.properties.decay_time / reference_decay)

        resolution_s = reference_lyso_resolution * light_factor * decay_factor

        return resolution_s * 1e12  # Convert to ps

    def get_specifications(self) -> Dict:
        """Get array specifications."""
        return {
            'material': self.material.value,
            'array_size_crystals': (self.n_crystals_x, self.n_crystals_y),
            'total_crystals': self.total_crystals,
            'crystal_size_mm': self.crystal_size,
            'array_dimensions_mm': self.array_size,
            'detection_efficiency_511keV': self.detection_efficiency,
            'energy_resolution_511keV_percent': self.energy_resolution(),
            'timing_resolution_ps': self.timing_resolution(),
            'light_yield_photons_MeV': self.properties.light_yield,
            'decay_time_ns': self.properties.decay_time * 1e9,
        }
