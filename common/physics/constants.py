"""
Physical constants for medical imaging systems.
"""

import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class PhysicsConstants:
    """Fundamental physical constants used in medical imaging."""

    # Electromagnetic constants
    SPEED_OF_LIGHT: float = 299792458.0  # m/s
    VACUUM_PERMEABILITY: float = 4 * np.pi * 1e-7  # H/m (μ₀)
    VACUUM_PERMITTIVITY: float = 8.854187817e-12  # F/m (ε₀)
    ELEMENTARY_CHARGE: float = 1.602176634e-19  # C

    # Quantum constants
    PLANCK_CONSTANT: float = 6.62607015e-34  # J·s
    REDUCED_PLANCK: float = 1.054571817e-34  # J·s (ℏ)
    BOLTZMANN_CONSTANT: float = 1.380649e-23  # J/K

    # Nuclear/Atomic constants
    ELECTRON_MASS: float = 9.1093837015e-31  # kg
    PROTON_MASS: float = 1.67262192369e-27  # kg
    AVOGADRO_NUMBER: float = 6.02214076e23  # mol⁻¹

    # MRI-specific constants
    GYROMAGNETIC_RATIO_PROTON: float = 42.577478518e6  # Hz/T (γ/2π for ¹H)
    GYROMAGNETIC_RATIO_CARBON13: float = 10.7084e6  # Hz/T (γ/2π for ¹³C)
    GYROMAGNETIC_RATIO_SODIUM23: float = 11.262e6  # Hz/T (γ/2π for ²³Na)
    GYROMAGNETIC_RATIO_PHOSPHORUS31: float = 17.235e6  # Hz/T (γ/2π for ³¹P)

    # X-ray/CT constants
    ELECTRON_REST_ENERGY: float = 511.0  # keV (m_e * c²)

    # PET isotope half-lives (seconds)
    HALFLIFE_F18: float = 6586.2  # ¹⁸F (109.77 min)
    HALFLIFE_C11: float = 1223.4  # ¹¹C (20.39 min)
    HALFLIFE_N13: float = 598.2  # ¹³N (9.97 min)
    HALFLIFE_O15: float = 122.24  # ¹⁵O (2.04 min)
    HALFLIFE_Ga68: float = 4080.0  # ⁶⁸Ga (68 min)
    HALFLIFE_Rb82: float = 76.4  # ⁸²Rb (1.27 min)

    # SPECT isotope half-lives (seconds)
    HALFLIFE_Tc99m: float = 21624.0  # ⁹⁹ᵐTc (6.01 hours)
    HALFLIFE_I123: float = 47520.0  # ¹²³I (13.2 hours)
    HALFLIFE_Tl201: float = 262800.0  # ²⁰¹Tl (73 hours)

    @classmethod
    def larmor_frequency(cls, field_strength: float, nucleus: str = 'H1') -> float:
        """
        Calculate Larmor frequency for a given field strength and nucleus.

        Args:
            field_strength: Magnetic field strength in Tesla
            nucleus: Nucleus type ('H1', 'C13', 'Na23', 'P31')

        Returns:
            Larmor frequency in Hz
        """
        gyro_ratios = {
            'H1': cls.GYROMAGNETIC_RATIO_PROTON,
            'C13': cls.GYROMAGNETIC_RATIO_CARBON13,
            'Na23': cls.GYROMAGNETIC_RATIO_SODIUM23,
            'P31': cls.GYROMAGNETIC_RATIO_PHOSPHORUS31,
        }
        gamma = gyro_ratios.get(nucleus, cls.GYROMAGNETIC_RATIO_PROTON)
        return gamma * field_strength

    @classmethod
    def decay_constant(cls, half_life: float) -> float:
        """Convert half-life to decay constant λ."""
        return np.log(2) / half_life

    @classmethod
    def activity_at_time(cls, initial_activity: float, half_life: float, time: float) -> float:
        """Calculate radioactive activity at a given time."""
        decay_const = cls.decay_constant(half_life)
        return initial_activity * np.exp(-decay_const * time)


# Tissue properties for imaging
TISSUE_PROPERTIES = {
    'water': {
        'T1_1.5T': 4000,  # ms
        'T1_3T': 4500,    # ms
        'T2': 2000,       # ms
        'density': 1.0,   # g/cm³
        'HU': 0,          # Hounsfield units
    },
    'fat': {
        'T1_1.5T': 260,
        'T1_3T': 380,
        'T2': 80,
        'density': 0.92,
        'HU': -100,
    },
    'muscle': {
        'T1_1.5T': 900,
        'T1_3T': 1400,
        'T2': 35,
        'density': 1.05,
        'HU': 40,
    },
    'white_matter': {
        'T1_1.5T': 780,
        'T1_3T': 1080,
        'T2': 90,
        'density': 1.04,
        'HU': 30,
    },
    'gray_matter': {
        'T1_1.5T': 920,
        'T1_3T': 1330,
        'T2': 100,
        'density': 1.04,
        'HU': 35,
    },
    'csf': {
        'T1_1.5T': 4000,
        'T1_3T': 4500,
        'T2': 2000,
        'density': 1.0,
        'HU': 15,
    },
    'bone_cortical': {
        'T1_1.5T': None,  # Very short T2*
        'T1_3T': None,
        'T2': 0.5,
        'density': 1.85,
        'HU': 1000,
    },
    'liver': {
        'T1_1.5T': 490,
        'T1_3T': 810,
        'T2': 45,
        'density': 1.05,
        'HU': 60,
    },
    'blood': {
        'T1_1.5T': 1400,
        'T1_3T': 1900,
        'T2': 250,
        'density': 1.06,
        'HU': 55,
    },
}
