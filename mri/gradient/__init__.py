"""
Gradient Coil Systems for MRI.

Includes coil design optimization with EM simulation and waveform generation.
"""

from .coil_system import GradientCoilSystem, GradientAxis
from .waveforms import GradientWaveform, TrapezoidalGradient, SinusoidalGradient

__all__ = [
    'GradientCoilSystem',
    'GradientAxis',
    'GradientWaveform',
    'TrapezoidalGradient',
    'SinusoidalGradient',
]
