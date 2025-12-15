"""
Coincidence Detection Electronics for PET Imaging.

Implements coincidence processing including timing windows,
random and scatter correction, and line-of-response determination.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum


class CoincidenceType(Enum):
    """Types of coincidence events in PET."""
    TRUE = "true"           # True coincidence from same annihilation
    SCATTERED = "scattered"  # One or both photons scattered
    RANDOM = "random"       # Uncorrelated singles
    MULTIPLE = "multiple"   # More than 2 events in window


@dataclass
class SingleEvent:
    """Single gamma detection event."""

    detector_id: int           # Detector module ID
    crystal_id: int            # Crystal within module
    timestamp: float           # Time in seconds
    energy: float              # Energy in keV
    position: Tuple[float, float, float]  # (x, y, z) in mm

    @property
    def is_valid(self) -> bool:
        """Check if event passes basic validation."""
        return 400 < self.energy < 650  # Typical 511 keV window


@dataclass
class CoincidenceEvent:
    """Coincidence event from two singles."""

    event1: SingleEvent
    event2: SingleEvent
    coincidence_type: CoincidenceType
    time_difference: float     # Time difference in seconds

    @property
    def lor_endpoints(self) -> Tuple[Tuple, Tuple]:
        """Get line of response endpoints."""
        return (self.event1.position, self.event2.position)

    @property
    def lor_midpoint(self) -> Tuple[float, float, float]:
        """Calculate LOR midpoint."""
        p1 = np.array(self.event1.position)
        p2 = np.array(self.event2.position)
        mid = (p1 + p2) / 2
        return tuple(mid)

    @property
    def sum_energy(self) -> float:
        """Sum of both event energies."""
        return self.event1.energy + self.event2.energy


class CoincidenceProcessor:
    """
    Coincidence processing unit for PET scanner.

    Identifies coincident gamma pairs from singles stream
    and classifies event types.
    """

    def __init__(self, coincidence_window: float = 4.5e-9,
                 energy_window: Tuple[float, float] = (425, 650),
                 n_detector_modules: int = 48):
        """
        Initialize coincidence processor.

        Args:
            coincidence_window: Coincidence time window in seconds
            energy_window: Energy acceptance window (low, high) in keV
            n_detector_modules: Number of detector modules in ring
        """
        self.coincidence_window = coincidence_window
        self.energy_window = energy_window
        self.n_modules = n_detector_modules

        # Singles buffer
        self._singles_buffer: List[SingleEvent] = []
        self._buffer_time_span = 10 * coincidence_window

        # Statistics
        self._stats = {
            'total_singles': 0,
            'prompts': 0,
            'true': 0,
            'scattered': 0,
            'randoms': 0,
            'multiples': 0,
        }

        # Delayed window for randoms estimation
        self.delayed_window_offset = 100e-9  # 100 ns

    def add_single(self, event: SingleEvent) -> List[CoincidenceEvent]:
        """
        Add a single event and check for coincidences.

        Args:
            event: Single detection event

        Returns:
            List of any new coincidence events
        """
        self._stats['total_singles'] += 1
        coincidences = []

        if not self._passes_energy_window(event):
            return coincidences

        # Check against buffer for coincidences
        for buffered in self._singles_buffer:
            time_diff = abs(event.timestamp - buffered.timestamp)

            if time_diff <= self.coincidence_window:
                # Found coincidence
                if self._is_valid_lor(event, buffered):
                    coin = self._classify_coincidence(event, buffered)
                    coincidences.append(coin)

        # Add to buffer and clean old events
        self._singles_buffer.append(event)
        self._clean_buffer(event.timestamp)

        return coincidences

    def _passes_energy_window(self, event: SingleEvent) -> bool:
        """Check if event passes energy window."""
        return self.energy_window[0] <= event.energy <= self.energy_window[1]

    def _is_valid_lor(self, event1: SingleEvent, event2: SingleEvent) -> bool:
        """Check if two events form a valid LOR."""
        # Events should be from different (opposite) detector modules
        module_diff = abs(event1.detector_id - event2.detector_id)

        # For a ring, opposite modules differ by ~n_modules/2
        min_separation = self.n_modules // 4
        max_separation = 3 * self.n_modules // 4

        return min_separation <= module_diff <= max_separation

    def _classify_coincidence(self, event1: SingleEvent,
                               event2: SingleEvent) -> CoincidenceEvent:
        """Classify coincidence type based on energy and timing."""
        time_diff = event1.timestamp - event2.timestamp

        # Energy sum check (scattered events lose energy)
        sum_energy = event1.energy + event2.energy

        if sum_energy < 900:  # Less than 2 × 450 keV
            coin_type = CoincidenceType.SCATTERED
            self._stats['scattered'] += 1
        else:
            coin_type = CoincidenceType.TRUE
            self._stats['true'] += 1

        self._stats['prompts'] += 1

        return CoincidenceEvent(
            event1=event1,
            event2=event2,
            coincidence_type=coin_type,
            time_difference=time_diff,
        )

    def _clean_buffer(self, current_time: float):
        """Remove old events from buffer."""
        cutoff_time = current_time - self._buffer_time_span
        self._singles_buffer = [e for e in self._singles_buffer
                                if e.timestamp > cutoff_time]

    def estimate_randoms(self, singles_rate_1: float,
                         singles_rate_2: float) -> float:
        """
        Estimate random coincidence rate.

        R = 2τ × S1 × S2

        Args:
            singles_rate_1: Singles rate in detector 1 (Hz)
            singles_rate_2: Singles rate in detector 2 (Hz)

        Returns:
            Estimated random rate (Hz)
        """
        return 2 * self.coincidence_window * singles_rate_1 * singles_rate_2

    def calculate_randoms_correction(self, prompt_sino: np.ndarray,
                                      delayed_sino: np.ndarray) -> np.ndarray:
        """
        Calculate randoms-corrected sinogram.

        Uses delayed window method.

        Args:
            prompt_sino: Prompt coincidence sinogram
            delayed_sino: Delayed coincidence sinogram

        Returns:
            Randoms-corrected sinogram
        """
        return prompt_sino - delayed_sino

    def deadtime_correction(self, measured_rate: float,
                            deadtime: float = 100e-9) -> float:
        """
        Apply deadtime correction to count rate.

        Using paralyzable model: m = n × exp(-n × τ)

        Args:
            measured_rate: Measured count rate (Hz)
            deadtime: Detector deadtime (s)

        Returns:
            Corrected count rate (Hz)
        """
        # Newton-Raphson solution to paralyzable equation
        n = measured_rate  # Initial guess

        for _ in range(10):
            f = n * np.exp(-n * deadtime) - measured_rate
            f_prime = np.exp(-n * deadtime) * (1 - n * deadtime)
            if abs(f_prime) > 1e-10:
                n = n - f / f_prime

        return max(measured_rate, n)

    def get_statistics(self) -> Dict:
        """Get coincidence processing statistics."""
        stats = self._stats.copy()

        if stats['prompts'] > 0:
            stats['true_fraction'] = stats['true'] / stats['prompts']
            stats['scatter_fraction'] = stats['scattered'] / stats['prompts']
        else:
            stats['true_fraction'] = 0
            stats['scatter_fraction'] = 0

        return stats

    def reset_statistics(self):
        """Reset statistics counters."""
        for key in self._stats:
            self._stats[key] = 0

    def calculate_necr(self, trues: float, randoms: float,
                       scatter: float, k: float = 1.0) -> float:
        """
        Calculate Noise Equivalent Count Rate.

        NECR = T² / (T + S + k×R)

        Args:
            trues: True coincidence rate
            randoms: Random coincidence rate
            scatter: Scatter rate
            k: Randoms variance factor (1 for subtraction, 2 for estimation)

        Returns:
            NECR in Hz
        """
        denominator = trues + scatter + k * randoms
        if denominator > 0:
            return trues**2 / denominator
        return 0


class CoincidenceSorter:
    """
    Sorts coincidence events into sinogram bins.
    """

    def __init__(self, n_radial_bins: int = 256,
                 n_angular_bins: int = 180,
                 n_planes: int = 47,
                 fov_diameter: float = 600.0):
        """
        Initialize coincidence sorter.

        Args:
            n_radial_bins: Number of radial bins (samples)
            n_angular_bins: Number of angular bins (views)
            n_planes: Number of axial planes
            fov_diameter: Field of view diameter in mm
        """
        self.n_radial = n_radial_bins
        self.n_angular = n_angular_bins
        self.n_planes = n_planes
        self.fov = fov_diameter

        # Bin size
        self.radial_bin_size = fov_diameter / n_radial_bins
        self.angular_bin_size = np.pi / n_angular_bins

        # Sinogram storage
        self.sinogram = np.zeros((n_planes, n_angular_bins, n_radial_bins))

    def add_coincidence(self, event: CoincidenceEvent):
        """
        Add coincidence event to sinogram.

        Args:
            event: Coincidence event to bin
        """
        p1 = np.array(event.event1.position)
        p2 = np.array(event.event2.position)

        # Calculate LOR parameters
        # Midpoint
        midpoint = (p1 + p2) / 2

        # Direction
        direction = p2 - p1
        direction_xy = direction[:2]
        length_xy = np.linalg.norm(direction_xy)

        if length_xy < 1e-6:
            return  # Invalid LOR

        # Angle (phi)
        phi = np.arctan2(direction_xy[1], direction_xy[0])
        if phi < 0:
            phi += np.pi

        # Radial offset (s)
        normal = np.array([-direction_xy[1], direction_xy[0]]) / length_xy
        s = np.dot(midpoint[:2], normal)

        # Z plane (average z)
        z_avg = midpoint[2]

        # Convert to bin indices
        phi_bin = int(phi / self.angular_bin_size)
        s_bin = int((s + self.fov / 2) / self.radial_bin_size)
        z_bin = int((z_avg + self.fov / 4) / (self.fov / 2) * self.n_planes)

        # Check bounds and increment
        if (0 <= phi_bin < self.n_angular and
            0 <= s_bin < self.n_radial and
            0 <= z_bin < self.n_planes):
            self.sinogram[z_bin, phi_bin, s_bin] += 1

    def get_sinogram(self, plane: int = None) -> np.ndarray:
        """
        Get sinogram data.

        Args:
            plane: Specific plane index (None for all)

        Returns:
            Sinogram array
        """
        if plane is not None:
            return self.sinogram[plane]
        return self.sinogram

    def clear(self):
        """Clear sinogram data."""
        self.sinogram.fill(0)
