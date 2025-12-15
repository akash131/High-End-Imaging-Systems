"""
Complete Detector Module for PET/SPECT.

Combines scintillator array with photodetector readout.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum

from ..scintillator import ScintillatorArray, CrystalMaterial


class DetectorType(Enum):
    """Photodetector types."""
    PMT = "pmt"           # Photomultiplier tube
    SIPM = "sipm"         # Silicon photomultiplier
    PSPMT = "pspmt"       # Position-sensitive PMT
    APD = "apd"           # Avalanche photodiode


@dataclass
class DetectorModuleConfig:
    """Configuration for a detector module."""

    # Scintillator
    crystal_material: CrystalMaterial = CrystalMaterial.LYSO
    n_crystals_x: int = 13
    n_crystals_y: int = 13
    crystal_size: Tuple[float, float, float] = (4.0, 4.0, 20.0)

    # Photodetector
    detector_type: DetectorType = DetectorType.SIPM
    n_photodetectors: int = 16  # e.g., 4x4 SiPM array

    # Readout
    use_doi: bool = False  # Depth of interaction
    doi_layers: int = 2


class DetectorModule:
    """
    Complete PET/SPECT detector module.

    Combines scintillator array with photodetector readout and
    positioning electronics.
    """

    def __init__(self, config: DetectorModuleConfig = None):
        """
        Initialize detector module.

        Args:
            config: Module configuration
        """
        self.config = config or DetectorModuleConfig()

        # Create scintillator array
        self.scintillator = ScintillatorArray(
            material=self.config.crystal_material,
            n_crystals_x=self.config.n_crystals_x,
            n_crystals_y=self.config.n_crystals_y,
            crystal_size=self.config.crystal_size,
        )

        # Photodetector parameters
        self._setup_photodetector()

        # Calibration data
        self._position_lut: Optional[np.ndarray] = None
        self._energy_calibration: Optional[np.ndarray] = None

    def _setup_photodetector(self):
        """Setup photodetector based on type."""
        if self.config.detector_type == DetectorType.SIPM:
            self.pde = 0.40  # Photon detection efficiency
            self.gain = 1e6  # Internal gain
            self.dark_count_rate = 100e3  # Hz per mm²
            self.crosstalk = 0.10  # Optical crosstalk probability
            self.timing_jitter = 100e-12  # seconds
        elif self.config.detector_type == DetectorType.PMT:
            self.pde = 0.25  # Quantum efficiency
            self.gain = 1e6
            self.dark_count_rate = 1e3  # Much lower than SiPM
            self.crosstalk = 0.0
            self.timing_jitter = 300e-12
        else:
            self.pde = 0.30
            self.gain = 1e5
            self.dark_count_rate = 1e4
            self.crosstalk = 0.05
            self.timing_jitter = 200e-12

    def process_event(self, light_photons: float,
                      crystal_idx: int,
                      timestamp: float = 0.0) -> Dict:
        """
        Process a scintillation event through the detector.

        Args:
            light_photons: Number of scintillation photons
            crystal_idx: Crystal where event occurred
            timestamp: Event timestamp in seconds

        Returns:
            Processed event dictionary
        """
        # Light collection efficiency
        light_collection = 0.7  # Typical

        # Detected photons (Poisson statistics)
        collected_photons = light_photons * light_collection
        detected_photons = np.random.poisson(collected_photons * self.pde)

        # Add crosstalk for SiPM
        if self.config.detector_type == DetectorType.SIPM:
            additional = np.random.poisson(detected_photons * self.crosstalk)
            detected_photons += additional

        # Energy signal (proportional to detected photons)
        energy_signal = detected_photons * self.gain

        # Timing with jitter
        timing = timestamp + np.random.normal(0, self.timing_jitter)

        # Position reconstruction using Anger logic
        if self._position_lut is not None:
            position = self._lookup_position(crystal_idx)
        else:
            position = self.scintillator.crystal_position(crystal_idx)

        return {
            'crystal_idx': crystal_idx,
            'position': position,
            'energy_signal': energy_signal,
            'detected_photons': detected_photons,
            'timestamp': timing,
            'valid': detected_photons > 0,
        }

    def _lookup_position(self, crystal_idx: int) -> Tuple[float, float]:
        """Look up calibrated crystal position."""
        if self._position_lut is None:
            return self.scintillator.crystal_position(crystal_idx)

        return tuple(self._position_lut[crystal_idx])

    def calibrate_energy(self, reference_events: List[Dict],
                         reference_energy: float = 511.0):
        """
        Calibrate energy response.

        Args:
            reference_events: List of events with known energy
            reference_energy: Reference energy in keV
        """
        self._energy_calibration = np.ones(self.scintillator.total_crystals)

        # Group events by crystal
        for crystal_idx in range(self.scintillator.total_crystals):
            crystal_events = [e for e in reference_events
                             if e.get('crystal_idx') == crystal_idx]

            if crystal_events:
                mean_signal = np.mean([e['energy_signal'] for e in crystal_events])
                self._energy_calibration[crystal_idx] = reference_energy / mean_signal

    def calibrate_position(self, flood_data: np.ndarray):
        """
        Calibrate position lookup table from flood source data.

        Args:
            flood_data: 2D histogram of flood acquisition
        """
        # Peak finding to identify crystal positions
        # Simplified - actual implementation would use clustering

        self._position_lut = np.zeros((self.scintillator.total_crystals, 2))

        for idx in range(self.scintillator.total_crystals):
            self._position_lut[idx] = self.scintillator.crystal_position(idx)

    def energy_to_kev(self, energy_signal: float, crystal_idx: int) -> float:
        """
        Convert raw energy signal to keV.

        Args:
            energy_signal: Raw energy signal
            crystal_idx: Crystal index for calibration lookup

        Returns:
            Energy in keV
        """
        if self._energy_calibration is not None:
            return energy_signal * self._energy_calibration[crystal_idx]
        else:
            # Default conversion (rough estimate)
            return energy_signal / self.gain / self.pde * 0.02  # Approximate keV/photon

    @property
    def module_dimensions(self) -> Tuple[float, float, float]:
        """Module dimensions (x, y, z) in mm."""
        return (
            self.scintillator.array_size[0] + 2,  # Add housing
            self.scintillator.array_size[1] + 2,
            self.config.crystal_size[2] + 10,  # Add photodetector depth
        )

    def get_specifications(self) -> Dict:
        """Get module specifications."""
        scint_specs = self.scintillator.get_specifications()

        return {
            **scint_specs,
            'detector_type': self.config.detector_type.value,
            'n_photodetectors': self.config.n_photodetectors,
            'photon_detection_efficiency': self.pde,
            'gain': self.gain,
            'timing_jitter_ps': self.timing_jitter * 1e12,
            'use_doi': self.config.use_doi,
            'module_dimensions_mm': self.module_dimensions,
        }
