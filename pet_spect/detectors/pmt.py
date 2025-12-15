"""
Photomultiplier Tube (PMT) Arrays for SPECT and Legacy PET.

Implements PMT modeling including quantum efficiency,
gain characteristics, and position-sensitive variants.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum


class PMTType(Enum):
    """Types of PMT."""
    CIRCULAR = "circular"           # Standard circular PMT
    SQUARE = "square"               # Square multi-anode
    POSITION_SENSITIVE = "pspmt"    # Position-sensitive PMT


@dataclass
class PMTProperties:
    """Physical properties of PMT device."""

    pmt_type: PMTType = PMTType.CIRCULAR

    # Geometry
    diameter: float = 76.0           # mm (3-inch PMT)
    photocathode_diameter: float = 70.0  # mm (active area)
    n_stages: int = 10               # Dynode stages

    # Photocathode
    quantum_efficiency: float = 0.25  # at peak wavelength
    peak_wavelength: float = 420      # nm
    photocathode_material: str = "bialkali"

    # Gain and noise
    gain: float = 1e6                # at operating voltage
    gain_variation: float = 0.05     # Relative variation
    dark_current: float = 2e-9       # A at room temperature

    # Timing
    transit_time: float = 50e-9      # s (electron transit)
    transit_time_spread: float = 1e-9  # s TTS (FWHM)
    rise_time: float = 2e-9          # s

    # Operating conditions
    operating_voltage: float = 1000  # V
    max_anode_current: float = 100e-6  # A

    @property
    def active_area(self) -> float:
        """Active photocathode area in mm²."""
        return np.pi * (self.photocathode_diameter / 2)**2

    def qe_at_wavelength(self, wavelength_nm: float) -> float:
        """
        Calculate QE at given wavelength.

        Args:
            wavelength_nm: Photon wavelength in nm

        Returns:
            Quantum efficiency at specified wavelength
        """
        # Bialkali spectral response (simplified)
        if self.photocathode_material == "bialkali":
            # Peak around 400-420 nm, falls off above 600 nm
            if wavelength_nm < 300:
                return 0.0
            elif wavelength_nm < 420:
                return self.quantum_efficiency * (wavelength_nm - 300) / 120
            elif wavelength_nm < 500:
                return self.quantum_efficiency
            elif wavelength_nm < 700:
                return self.quantum_efficiency * (700 - wavelength_nm) / 200
            else:
                return 0.0
        else:
            # Generic response
            sigma = 100  # nm
            return self.quantum_efficiency * np.exp(
                -((wavelength_nm - self.peak_wavelength) / sigma)**2 / 2
            )


class PMTArray:
    """
    Array of PMTs for gamma camera (SPECT) or legacy PET.
    """

    def __init__(self, n_pmts: int = 59,  # Hexagonal array
                 arrangement: str = "hexagonal",
                 properties: PMTProperties = None):
        """
        Initialize PMT array.

        Args:
            n_pmts: Number of PMTs
            arrangement: Array arrangement ('hexagonal', 'rectangular')
            properties: PMT device properties
        """
        self.n_pmts = n_pmts
        self.arrangement = arrangement
        self.properties = properties or PMTProperties()

        # Calculate positions
        self.positions = self._generate_positions()

        # Gain calibration
        self._gain_factors = np.ones(n_pmts)

    def _generate_positions(self) -> np.ndarray:
        """Generate PMT center positions."""
        positions = []

        if self.arrangement == "hexagonal":
            # Hexagonal close-packed arrangement
            spacing = self.properties.diameter
            rings = int(np.ceil(np.sqrt(self.n_pmts / 3)))

            count = 0
            for ring in range(rings + 1):
                if ring == 0:
                    positions.append([0.0, 0.0])
                    count += 1
                else:
                    for i in range(6 * ring):
                        if count >= self.n_pmts:
                            break
                        angle = i * np.pi / (3 * ring)
                        r = ring * spacing * np.sqrt(3) / 2
                        x = r * np.cos(angle)
                        y = r * np.sin(angle)
                        positions.append([x, y])
                        count += 1

        else:  # rectangular
            n_side = int(np.ceil(np.sqrt(self.n_pmts)))
            spacing = self.properties.diameter

            for i in range(n_side):
                for j in range(n_side):
                    if len(positions) < self.n_pmts:
                        x = (i - (n_side - 1) / 2) * spacing
                        y = (j - (n_side - 1) / 2) * spacing
                        positions.append([x, y])

        return np.array(positions[:self.n_pmts])

    def light_distribution(self, event_position: Tuple[float, float],
                           light_spread_sigma: float = 10.0) -> np.ndarray:
        """
        Calculate light distribution on PMT array from event position.

        Args:
            event_position: (x, y) event position in mm
            light_spread_sigma: Light spread parameter in mm

        Returns:
            Array of relative light intensity on each PMT
        """
        x_event, y_event = event_position
        distribution = np.zeros(self.n_pmts)

        for i, (x_pmt, y_pmt) in enumerate(self.positions):
            distance = np.sqrt((x_event - x_pmt)**2 + (y_event - y_pmt)**2)
            distribution[i] = np.exp(-distance**2 / (2 * light_spread_sigma**2))

        # Normalize
        distribution /= np.sum(distribution)

        return distribution

    def detect_photons(self, incident_photons: np.ndarray,
                       wavelength_nm: float = 420) -> np.ndarray:
        """
        Simulate photon detection across array.

        Args:
            incident_photons: Array of incident photon counts per PMT
            wavelength_nm: Photon wavelength

        Returns:
            Array of photoelectrons per PMT
        """
        qe = self.properties.qe_at_wavelength(wavelength_nm)

        photoelectrons = np.random.binomial(
            incident_photons.astype(int), qe
        )

        return photoelectrons

    def amplify_signal(self, photoelectrons: np.ndarray) -> np.ndarray:
        """
        Amplify photoelectrons through dynode chain.

        Args:
            photoelectrons: Number of photoelectrons per PMT

        Returns:
            Output signal (in electrons)
        """
        signals = np.zeros(self.n_pmts)

        for i in range(self.n_pmts):
            if photoelectrons[i] > 0:
                # Gain with Poisson fluctuations at each dynode stage
                gain = self.properties.gain * self._gain_factors[i]
                gain_variation = gain * self.properties.gain_variation

                signal = photoelectrons[i] * np.random.normal(gain, gain_variation)
                signals[i] = max(0, signal)

        return signals

    def add_dark_current(self, integration_time: float) -> np.ndarray:
        """
        Generate dark current contribution.

        Args:
            integration_time: Integration time in seconds

        Returns:
            Dark current signal per PMT (in electrons)
        """
        dark_electrons = self.properties.dark_current / 1.6e-19  # Convert A to electrons/s

        return np.random.poisson(dark_electrons * integration_time, self.n_pmts)

    def anger_positioning(self, signals: np.ndarray) -> Tuple[float, float]:
        """
        Calculate event position using Anger logic.

        Args:
            signals: Signal from each PMT

        Returns:
            (x, y) calculated position in mm
        """
        total_signal = np.sum(signals)
        if total_signal <= 0:
            return 0.0, 0.0

        x_weighted = np.sum(self.positions[:, 0] * signals)
        y_weighted = np.sum(self.positions[:, 1] * signals)

        return x_weighted / total_signal, y_weighted / total_signal

    def timing_measurement(self, photoelectrons: int) -> float:
        """
        Calculate event timing with transit time spread.

        Args:
            photoelectrons: Total number of photoelectrons

        Returns:
            Timing uncertainty in seconds (FWHM)
        """
        if photoelectrons <= 0:
            return float('inf')

        # TTS improves with √N
        return self.properties.transit_time_spread / np.sqrt(photoelectrons)

    def calibrate_gains(self, reference_signals: np.ndarray):
        """
        Calibrate PMT gains from uniform flood data.

        Args:
            reference_signals: Average signals from uniform illumination
        """
        mean_signal = np.mean(reference_signals)
        self._gain_factors = mean_signal / reference_signals

    @property
    def array_diameter(self) -> float:
        """Approximate array diameter in mm."""
        max_dist = np.max(np.sqrt(self.positions[:, 0]**2 + self.positions[:, 1]**2))
        return 2 * (max_dist + self.properties.diameter / 2)

    def get_specifications(self) -> Dict:
        """Get array specifications."""
        return {
            'n_pmts': self.n_pmts,
            'arrangement': self.arrangement,
            'pmt_type': self.properties.pmt_type.value,
            'pmt_diameter_mm': self.properties.diameter,
            'array_diameter_mm': self.array_diameter,
            'quantum_efficiency': self.properties.quantum_efficiency,
            'peak_wavelength_nm': self.properties.peak_wavelength,
            'gain': self.properties.gain,
            'transit_time_spread_ns': self.properties.transit_time_spread * 1e9,
            'operating_voltage_V': self.properties.operating_voltage,
        }


class PositionSensitivePMT(PMTArray):
    """
    Position-sensitive PMT (PS-PMT) for compact PET/SPECT modules.

    Provides intrinsic position sensitivity within single tube.
    """

    def __init__(self, active_area: float = 49.0,  # mm × mm (e.g., Hamamatsu H8500)
                 n_anodes_x: int = 8,
                 n_anodes_y: int = 8):
        """
        Initialize PS-PMT.

        Args:
            active_area: Active area size in mm
            n_anodes_x: Number of anodes in x
            n_anodes_y: Number of anodes in y
        """
        self.active_area = active_area
        self.n_anodes_x = n_anodes_x
        self.n_anodes_y = n_anodes_y

        # Use single PMT properties
        properties = PMTProperties(
            pmt_type=PMTType.POSITION_SENSITIVE,
            diameter=active_area + 4,  # Add housing
            photocathode_diameter=active_area,
            quantum_efficiency=0.22,  # Typical for PS-PMT
        )

        # Initialize as 1 PMT, but with multiple anodes
        super().__init__(n_pmts=1, properties=properties)

        # Generate anode positions
        self.anode_positions = self._generate_anode_positions()

    def _generate_anode_positions(self) -> np.ndarray:
        """Generate anode pad positions."""
        positions = []
        anode_pitch = self.active_area / self.n_anodes_x

        for i in range(self.n_anodes_x):
            for j in range(self.n_anodes_y):
                x = (i - (self.n_anodes_x - 1) / 2) * anode_pitch
                y = (j - (self.n_anodes_y - 1) / 2) * anode_pitch
                positions.append([x, y])

        return np.array(positions)

    @property
    def n_anodes(self) -> int:
        """Total number of anodes."""
        return self.n_anodes_x * self.n_anodes_y

    def detect_event(self, position: Tuple[float, float],
                     n_photons: int,
                     wavelength_nm: float = 420) -> Dict:
        """
        Detect event and determine position from anode signals.

        Args:
            position: True event position (x, y) in mm
            n_photons: Number of incident photons
            wavelength_nm: Photon wavelength

        Returns:
            Event dictionary with signals and reconstructed position
        """
        # Calculate light distribution on anodes
        light_dist = self.light_distribution(position, light_spread_sigma=3.0)

        # Distribute photons to anodes based on light distribution
        anode_signals = np.zeros(self.n_anodes)
        qe = self.properties.qe_at_wavelength(wavelength_nm)

        for i in range(self.n_anodes):
            expected_photons = n_photons * light_dist[i]
            detected = np.random.binomial(int(expected_photons), qe)
            anode_signals[i] = detected * self.properties.gain

        # Position reconstruction
        total = np.sum(anode_signals)
        if total > 0:
            x_calc = np.sum(self.anode_positions[:, 0] * anode_signals) / total
            y_calc = np.sum(self.anode_positions[:, 1] * anode_signals) / total
        else:
            x_calc, y_calc = 0.0, 0.0

        return {
            'true_position': position,
            'anode_signals': anode_signals,
            'total_signal': total,
            'reconstructed_position': (x_calc, y_calc),
            'position_error': np.sqrt((x_calc - position[0])**2 +
                                      (y_calc - position[1])**2),
        }

    def light_distribution(self, position: Tuple[float, float],
                           light_spread_sigma: float = 3.0) -> np.ndarray:
        """Override for anode-based distribution."""
        x_event, y_event = position
        distribution = np.zeros(self.n_anodes)

        for i, (x_anode, y_anode) in enumerate(self.anode_positions):
            distance = np.sqrt((x_event - x_anode)**2 + (y_event - y_anode)**2)
            distribution[i] = np.exp(-distance**2 / (2 * light_spread_sigma**2))

        total = np.sum(distribution)
        if total > 0:
            distribution /= total

        return distribution
