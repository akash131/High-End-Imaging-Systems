"""
PET-MRI Hybrid System - Extremely Challenging Integration.

Key challenges:
- PMTs cannot operate in magnetic fields → SiPM required
- PET electronics cause RF interference with MRI
- MRI gradients induce eddy currents in PET
- MR-based attenuation correction is complex
"""

from .pet_mri_system import PETMRISystem, PETMRIArchitecture
from .mr_compatible_pet import MRCompatiblePET, ShieldingDesign
from .interference import InterferenceMitigation, RFShielding

__all__ = [
    'PETMRISystem',
    'PETMRIArchitecture',
    'MRCompatiblePET',
    'ShieldingDesign',
    'InterferenceMitigation',
    'RFShielding',
]
