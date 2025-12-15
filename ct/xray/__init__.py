"""
X-ray Tube and Detector Array Design for CT Scanners.
"""

from .tube import XRayTube, AnodeType, FocalSpot
from .detectors import DetectorArray, DetectorType, ScintillatorMaterial

__all__ = [
    'XRayTube',
    'AnodeType',
    'FocalSpot',
    'DetectorArray',
    'DetectorType',
    'ScintillatorMaterial',
]
