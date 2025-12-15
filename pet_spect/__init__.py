"""
PET/SPECT Imaging Systems

Comprehensive modules for nuclear medicine imaging including:
- Scintillator crystal arrays
- Photomultiplier and SiPM detector systems
- Coincidence detection electronics (PET)
- Attenuation correction algorithms
"""

from .scintillator import ScintillatorArray, CrystalMaterial
from .detectors import DetectorModule, SiPMArray, PMTArray
from .coincidence import CoincidenceProcessor, TimeOfFlight
from .attenuation import AttenuationCorrection, CTBasedAC

__all__ = [
    'ScintillatorArray',
    'CrystalMaterial',
    'DetectorModule',
    'SiPMArray',
    'PMTArray',
    'CoincidenceProcessor',
    'TimeOfFlight',
    'AttenuationCorrection',
    'CTBasedAC',
]
