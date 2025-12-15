"""
SPECT-CT Hybrid System.

Combines single photon emission tomography with CT for
attenuation correction and anatomical localization.
"""

from .spect_ct_system import SPECTCTSystem, GammaCameraConfiguration

__all__ = [
    'SPECTCTSystem',
    'GammaCameraConfiguration',
]
