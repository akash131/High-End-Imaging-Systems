"""
Hybrid Imaging Systems

Comprehensive modules for combined modality imaging including:
- PET-MRI integration (extremely challenging due to magnetic interference)
- PET-CT fusion systems
- SPECT-CT combinations
"""

from .pet_mri import PETMRISystem, MRCompatiblePET, InterferenceMitigation
from .pet_ct import PETCTSystem, CTBasedPETCorrection
from .spect_ct import SPECTCTSystem

__all__ = [
    'PETMRISystem',
    'MRCompatiblePET',
    'InterferenceMitigation',
    'PETCTSystem',
    'CTBasedPETCorrection',
    'SPECTCTSystem',
]
