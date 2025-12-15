"""
Photomultiplier and SiPM Detector Systems for PET/SPECT.
"""

from .detector_module import DetectorModule, DetectorType
from .sipm import SiPMArray, SiPMProperties
from .pmt import PMTArray, PMTProperties

__all__ = [
    'DetectorModule',
    'DetectorType',
    'SiPMArray',
    'SiPMProperties',
    'PMTArray',
    'PMTProperties',
]
