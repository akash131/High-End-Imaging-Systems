"""
Time-of-Flight PET Processing.

Implements TOF timing measurements and TOF-weighted reconstruction.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass

from .coincidence_processor import CoincidenceEvent


@dataclass
class TOFEvent(CoincidenceEvent):
    """Coincidence event with TOF information."""

    tof_position: float = 0.0      # Position along LOR from TOF (mm)
    tof_uncertainty: float = 0.0   # Position uncertainty (mm FWHM)


class TimeOfFlight:
    """
    Time-of-Flight processing for PET.

    Converts timing differences to spatial localization along LOR.
    """

    SPEED_OF_LIGHT = 299.792  # mm/ns

    def __init__(self, timing_resolution: float = 200e-12):
        """
        Initialize TOF processor.

        Args:
            timing_resolution: System timing resolution in seconds (FWHM)
        """
        self.timing_resolution = timing_resolution

        # Spatial resolution from timing
        self._calculate_spatial_resolution()

    def _calculate_spatial_resolution(self):
        """Calculate spatial resolution from timing resolution."""
        # Δx = c × Δt / 2
        timing_ns = self.timing_resolution * 1e9
        self.spatial_resolution = self.SPEED_OF_LIGHT * timing_ns / 2  # mm FWHM

    def process_coincidence(self, event: CoincidenceEvent) -> TOFEvent:
        """
        Process coincidence event for TOF information.

        Args:
            event: Standard coincidence event

        Returns:
            TOF-enhanced event
        """
        # Time difference (event1 - event2)
        dt = event.time_difference

        # Position along LOR
        # Positive = closer to detector 1
        tof_offset = self.SPEED_OF_LIGHT * dt * 1e9 / 2  # mm

        return TOFEvent(
            event1=event.event1,
            event2=event.event2,
            coincidence_type=event.coincidence_type,
            time_difference=event.time_difference,
            tof_position=tof_offset,
            tof_uncertainty=self.spatial_resolution,
        )

    def tof_weight_kernel(self, distance_from_center: float) -> float:
        """
        Calculate TOF weighting for a point along LOR.

        Uses Gaussian kernel based on timing resolution.

        Args:
            distance_from_center: Distance from TOF-determined position (mm)

        Returns:
            Weight factor (0-1)
        """
        # Gaussian weight
        sigma = self.spatial_resolution / 2.355  # Convert FWHM to sigma
        return np.exp(-distance_from_center**2 / (2 * sigma**2))

    def tof_gain_factor(self, object_diameter: float) -> float:
        """
        Calculate SNR improvement from TOF.

        Gain ≈ D / Δx, where D is object diameter and Δx is TOF resolution

        Args:
            object_diameter: Object/patient diameter in mm

        Returns:
            SNR gain factor
        """
        if self.spatial_resolution > 0:
            return np.sqrt(object_diameter / self.spatial_resolution)
        return 1.0

    def get_specifications(self) -> Dict:
        """Get TOF specifications."""
        return {
            'timing_resolution_ps': self.timing_resolution * 1e12,
            'spatial_resolution_mm': self.spatial_resolution,
            'snr_gain_35cm': self.tof_gain_factor(350),
            'snr_gain_40cm': self.tof_gain_factor(400),
        }


class TOFReconstruction:
    """
    TOF-weighted image reconstruction for PET.
    """

    def __init__(self, matrix_size: int = 128,
                 pixel_size: float = 4.0,
                 tof_processor: TimeOfFlight = None):
        """
        Initialize TOF reconstructor.

        Args:
            matrix_size: Image matrix size
            pixel_size: Pixel size in mm
            tof_processor: TOF processor for timing information
        """
        self.matrix_size = matrix_size
        self.pixel_size = pixel_size
        self.fov = matrix_size * pixel_size

        self.tof = tof_processor or TimeOfFlight()

        # Image grid
        coords = np.linspace(-self.fov/2, self.fov/2, matrix_size)
        self.x, self.y = np.meshgrid(coords, coords, indexing='ij')

    def backproject_tof_event(self, event: TOFEvent) -> np.ndarray:
        """
        Backproject single TOF event with spatial weighting.

        Args:
            event: TOF coincidence event

        Returns:
            Backprojected image contribution
        """
        image = np.zeros((self.matrix_size, self.matrix_size))

        p1 = np.array(event.event1.position[:2])
        p2 = np.array(event.event2.position[:2])

        # LOR direction
        lor_dir = p2 - p1
        lor_length = np.linalg.norm(lor_dir)
        if lor_length < 1e-6:
            return image

        lor_dir_norm = lor_dir / lor_length

        # LOR midpoint
        midpoint = (p1 + p2) / 2

        # TOF-determined position
        tof_center = midpoint + event.tof_position * lor_dir_norm

        # Calculate distance of each pixel to LOR and TOF center
        for i in range(self.matrix_size):
            for j in range(self.matrix_size):
                pixel_pos = np.array([self.x[i, j], self.y[i, j]])

                # Distance to LOR
                to_pixel = pixel_pos - p1
                lor_distance = np.abs(np.cross(lor_dir_norm, to_pixel))

                # Only consider pixels near LOR
                if lor_distance > self.pixel_size:
                    continue

                # Distance along LOR from TOF center
                projection = np.dot(to_pixel, lor_dir_norm)
                tof_distance = np.abs(projection - event.tof_position -
                                     np.dot(midpoint - p1, lor_dir_norm))

                # TOF weight
                weight = self.tof.tof_weight_kernel(tof_distance)

                image[i, j] += weight

        return image

    def reconstruct_tof_mlem(self, events: List[TOFEvent],
                              n_iterations: int = 10,
                              n_subsets: int = 8) -> np.ndarray:
        """
        TOF-OSEM reconstruction from list mode data.

        Args:
            events: List of TOF coincidence events
            n_iterations: Number of iterations
            n_subsets: Number of subsets

        Returns:
            Reconstructed image
        """
        # Initialize uniform image
        image = np.ones((self.matrix_size, self.matrix_size)) * 0.01

        n_events = len(events)
        subset_size = n_events // n_subsets

        for iteration in range(n_iterations):
            for subset in range(n_subsets):
                # Get subset events
                start = subset * subset_size
                end = start + subset_size
                subset_events = events[start:end]

                # Accumulate ratio updates
                update = np.zeros_like(image)
                sensitivity = np.zeros_like(image)

                for event in subset_events:
                    # Forward project current image along LOR
                    lor_sum = self._forward_project_lor(image, event)

                    if lor_sum > 1e-10:
                        # Backproject ratio
                        bp = self.backproject_tof_event(event)
                        update += bp / lor_sum
                        sensitivity += bp

                # Update image
                sensitivity = np.maximum(sensitivity, 1e-10)
                image *= update / sensitivity

                # Enforce positivity
                image = np.maximum(image, 1e-10)

        return image

    def _forward_project_lor(self, image: np.ndarray,
                              event: TOFEvent) -> float:
        """
        Forward project image along TOF-weighted LOR.

        Args:
            image: Current image estimate
            event: TOF event

        Returns:
            Weighted sum along LOR
        """
        p1 = np.array(event.event1.position[:2])
        p2 = np.array(event.event2.position[:2])

        lor_dir = p2 - p1
        lor_length = np.linalg.norm(lor_dir)
        if lor_length < 1e-6:
            return 0.0

        lor_dir_norm = lor_dir / lor_length
        midpoint = (p1 + p2) / 2

        # Sample along LOR
        n_samples = int(lor_length / self.pixel_size) + 1
        total = 0.0

        for s in range(n_samples):
            t = s / max(n_samples - 1, 1)
            point = p1 + t * lor_dir

            # TOF weight
            tof_distance = np.linalg.norm(point - midpoint) - event.tof_position
            tof_weight = self.tof.tof_weight_kernel(tof_distance)

            # Interpolate image
            ix = int((point[0] + self.fov/2) / self.pixel_size)
            iy = int((point[1] + self.fov/2) / self.pixel_size)

            if 0 <= ix < self.matrix_size and 0 <= iy < self.matrix_size:
                total += image[ix, iy] * tof_weight

        return total * self.pixel_size

    def compare_tof_nontof(self, events: List[TOFEvent],
                           n_iterations: int = 10) -> Dict:
        """
        Compare TOF and non-TOF reconstruction quality.

        Args:
            events: List of TOF events
            n_iterations: Number of iterations

        Returns:
            Comparison metrics
        """
        # TOF reconstruction
        image_tof = self.reconstruct_tof_mlem(events, n_iterations)

        # Non-TOF reconstruction (ignore TOF information)
        non_tof_events = []
        for event in events:
            non_tof = TOFEvent(
                event1=event.event1,
                event2=event.event2,
                coincidence_type=event.coincidence_type,
                time_difference=0,  # Zero out TOF
                tof_position=0,
                tof_uncertainty=float('inf'),
            )
            non_tof_events.append(non_tof)

        # For non-TOF, use large uncertainty
        original_sigma = self.tof.spatial_resolution
        self.tof.spatial_resolution = 1000  # Very large = uniform weight
        image_nontof = self.reconstruct_tof_mlem(non_tof_events, n_iterations)
        self.tof.spatial_resolution = original_sigma

        # Compare
        snr_tof = np.mean(image_tof) / np.std(image_tof)
        snr_nontof = np.mean(image_nontof) / np.std(image_nontof)

        return {
            'image_tof': image_tof,
            'image_nontof': image_nontof,
            'snr_tof': snr_tof,
            'snr_nontof': snr_nontof,
            'snr_improvement': snr_tof / snr_nontof if snr_nontof > 0 else 0,
        }
