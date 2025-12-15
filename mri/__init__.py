"""
MRI Scanner Systems

Comprehensive modules for MRI scanner design and simulation including:
- Superconducting magnet design and cryogenics
- Gradient coil optimization with EM simulation
- RF pulse sequence engineering
- Quench protection systems
- Shim coil arrays for field homogeneity
"""

from .magnet import SuperconductingMagnet, CryogenicSystem
from .gradient import GradientCoilSystem, GradientWaveform
from .rf_pulse import RFPulseSequence, RFCoil
from .quench import QuenchProtectionSystem
from .shim import ShimCoilArray, SphericalHarmonics

__all__ = [
    'SuperconductingMagnet',
    'CryogenicSystem',
    'GradientCoilSystem',
    'GradientWaveform',
    'RFPulseSequence',
    'RFCoil',
    'QuenchProtectionSystem',
    'ShimCoilArray',
    'SphericalHarmonics',
]
