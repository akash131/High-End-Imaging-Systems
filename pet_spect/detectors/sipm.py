"""
Silicon Photomultiplier (SiPM) Arrays for PET/SPECT.

Implements SiPM modeling including photon detection efficiency,
dark counts, crosstalk, and timing characteristics.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum


@dataclass
class SiPMProperties:
    """Physical properties of SiPM device."""

    # Geometry
    active_area: float = 3.0         # mm × mm (e.g., 3x3 mm)
    microcell_pitch: float = 50e-3   # mm (50 μm)
    fill_factor: float = 0.64        # Active fraction of surface

    # Performance at operating conditions
    breakdown_voltage: float = 24.5  # V
    overvoltage: float = 3.0         # V above breakdown
    photon_detection_efficiency: float = 0.40  # at peak wavelength
    peak_wavelength: float = 420     # nm

    # Noise characteristics
    dark_count_rate: float = 100e3   # Hz/mm² at 20°C
    crosstalk_probability: float = 0.10
    afterpulse_probability: float = 0.03

    # Timing
    single_photon_timing_resolution: float = 100e-12  # s FWHM
    recovery_time: float = 50e-9     # s

    # Temperature dependence
    pde_temp_coeff: float = -0.003   # /°C
    dcr_temp_coeff: float = 0.08     # /°C (doubles every ~8°C)

    @property
    def n_microcells(self) -> int:
        """Number of microcells in device."""
        cells_per_side = int(self.active_area / self.microcell_pitch)
        return int(cells_per_side**2 * self.fill_factor)

    @property
    def dynamic_range(self) -> int:
        """Maximum number of simultaneous photons (limited by microcells)."""
        return self.n_microcells

    def pde_at_wavelength(self, wavelength_nm: float) -> float:
        """
        Calculate PDE at given wavelength.

        Args:
            wavelength_nm: Photon wavelength in nm

        Returns:
            PDE at specified wavelength
        """
        # Simplified spectral response (Gaussian approximation)
        sigma = 50  # nm (typical bandwidth)
        spectral_factor = np.exp(-((wavelength_nm - self.peak_wavelength) / sigma)**2 / 2)

        return self.photon_detection_efficiency * spectral_factor

    def dcr_at_temperature(self, temperature_c: float) -> float:
        """
        Calculate dark count rate at given temperature.

        Args:
            temperature_c: Temperature in Celsius

        Returns:
            Dark count rate in Hz/mm²
        """
        # DCR approximately doubles every 8°C
        delta_t = temperature_c - 20  # Reference at 20°C
        return self.dark_count_rate * 2**(delta_t / 8)


class SiPMArray:
    """
    Array of SiPM devices for PET detector readout.
    """

    def __init__(self, n_x: int = 4, n_y: int = 4,
                 properties: SiPMProperties = None,
                 operating_temp: float = 20.0):
        """
        Initialize SiPM array.

        Args:
            n_x: Number of SiPMs in x direction
            n_y: Number of SiPMs in y direction
            properties: SiPM device properties
            operating_temp: Operating temperature in Celsius
        """
        self.n_x = n_x
        self.n_y = n_y
        self.properties = properties or SiPMProperties()
        self.operating_temp = operating_temp

        # Bias and readout
        self.bias_voltage = (self.properties.breakdown_voltage +
                            self.properties.overvoltage)

        # Gain (single microcell charge)
        self.cell_capacitance = 90e-15  # F (typical)
        self.gain = self.cell_capacitance * self.properties.overvoltage / 1.6e-19

    @property
    def total_sipms(self) -> int:
        """Total number of SiPMs in array."""
        return self.n_x * self.n_y

    @property
    def array_size(self) -> Tuple[float, float]:
        """Array dimensions in mm."""
        sipm_pitch = self.properties.active_area + 0.2  # 0.2mm gap
        return (self.n_x * sipm_pitch, self.n_y * sipm_pitch)

    def sipm_position(self, idx: int) -> Tuple[float, float]:
        """
        Get center position of SiPM by index.

        Args:
            idx: SiPM index

        Returns:
            (x, y) position in mm
        """
        sipm_pitch = self.properties.active_area + 0.2
        ix = idx % self.n_x
        iy = idx // self.n_x

        x = (ix - (self.n_x - 1) / 2) * sipm_pitch
        y = (iy - (self.n_y - 1) / 2) * sipm_pitch

        return x, y

    def detect_photons(self, incident_photons: np.ndarray,
                       wavelength_nm: float = 420) -> np.ndarray:
        """
        Simulate photon detection across array.

        Args:
            incident_photons: Array of incident photon counts per SiPM
            wavelength_nm: Photon wavelength

        Returns:
            Array of detected photon counts (including noise)
        """
        n_sipms = len(incident_photons)
        detected = np.zeros(n_sipms)

        pde = self.properties.pde_at_wavelength(wavelength_nm)

        for i in range(n_sipms):
            # Primary detections (binomial process)
            n_primary = np.random.binomial(int(incident_photons[i]), pde)

            # Crosstalk
            n_crosstalk = np.random.binomial(
                n_primary, self.properties.crosstalk_probability
            )

            # Afterpulses
            n_afterpulse = np.random.binomial(
                n_primary, self.properties.afterpulse_probability
            )

            # Saturation (microcell limit)
            total = min(n_primary + n_crosstalk + n_afterpulse,
                       self.properties.n_microcells)

            detected[i] = total

        return detected

    def add_dark_counts(self, integration_time: float) -> np.ndarray:
        """
        Generate dark count contribution.

        Args:
            integration_time: Integration time in seconds

        Returns:
            Array of dark counts per SiPM
        """
        dcr = self.properties.dcr_at_temperature(self.operating_temp)
        area = self.properties.active_area**2  # mm²

        mean_dark_counts = dcr * area * integration_time

        return np.random.poisson(mean_dark_counts, self.total_sipms)

    def readout_signal(self, detected_photons: np.ndarray) -> np.ndarray:
        """
        Convert detected photons to output signal.

        Args:
            detected_photons: Detected photon counts per SiPM

        Returns:
            Output signal (arbitrary units proportional to charge)
        """
        return detected_photons * self.gain

    def timing_measurement(self, n_photons: int) -> float:
        """
        Calculate expected timing resolution for n photons.

        Args:
            n_photons: Number of detected photons

        Returns:
            Timing resolution in seconds (FWHM)
        """
        if n_photons <= 0:
            return float('inf')

        # Timing improves with √N
        sptr = self.properties.single_photon_timing_resolution
        return sptr / np.sqrt(n_photons)

    def anger_positioning(self, signals: np.ndarray) -> Tuple[float, float]:
        """
        Calculate event position using Anger logic.

        Args:
            signals: Signal from each SiPM

        Returns:
            (x, y) calculated position in mm
        """
        total_signal = np.sum(signals)
        if total_signal <= 0:
            return 0.0, 0.0

        x_weighted = 0.0
        y_weighted = 0.0

        for i in range(self.total_sipms):
            px, py = self.sipm_position(i)
            x_weighted += px * signals[i]
            y_weighted += py * signals[i]

        return x_weighted / total_signal, y_weighted / total_signal

    def get_specifications(self) -> Dict:
        """Get array specifications."""
        return {
            'array_size': (self.n_x, self.n_y),
            'total_sipms': self.total_sipms,
            'sipm_active_area_mm': self.properties.active_area,
            'array_dimensions_mm': self.array_size,
            'pde_peak': self.properties.photon_detection_efficiency,
            'peak_wavelength_nm': self.properties.peak_wavelength,
            'n_microcells': self.properties.n_microcells,
            'gain': self.gain,
            'dcr_hz_mm2': self.properties.dcr_at_temperature(self.operating_temp),
            'crosstalk': self.properties.crosstalk_probability,
            'sptr_ps': self.properties.single_photon_timing_resolution * 1e12,
            'operating_temp_C': self.operating_temp,
            'bias_voltage_V': self.bias_voltage,
        }
