"""
CT Scanner Systems

Comprehensive modules for CT scanner design and simulation including:
- X-ray tube and detector array design
- Gantry rotation mechanics with sub-millisecond timing
- Iterative reconstruction algorithms
- Dose optimization systems
"""

from .xray import XRayTube, DetectorArray
from .gantry import GantrySystem, HelicalScanner
from .reconstruction import (
    FilteredBackProjection,
    IterativeReconstructor,
    ModelBasedIterativeReconstruction,
)
from .dose import DoseOptimizer, CTDICalculator

__all__ = [
    'XRayTube',
    'DetectorArray',
    'GantrySystem',
    'HelicalScanner',
    'FilteredBackProjection',
    'IterativeReconstructor',
    'ModelBasedIterativeReconstruction',
    'DoseOptimizer',
    'CTDICalculator',
]
