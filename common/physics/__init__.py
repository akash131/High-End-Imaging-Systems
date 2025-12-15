"""
Physics models and constants for medical imaging.
"""

from .constants import PhysicsConstants
from .electromagnetic import ElectromagneticField, MaxwellSolver
from .nuclear import NuclearDecay, GammaEmission
from .interactions import PhotonInteraction, ComptonScatter

__all__ = [
    'PhysicsConstants',
    'ElectromagneticField',
    'MaxwellSolver',
    'NuclearDecay',
    'GammaEmission',
    'PhotonInteraction',
    'ComptonScatter',
]
