"""
CT Gantry System with Sub-millisecond Timing Control.

Implements gantry rotation mechanics, geometry calculations,
and timing synchronization for CT scanning.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass, field
from enum import Enum


class RotationMode(Enum):
    """Gantry rotation modes."""
    CONTINUOUS = "continuous"     # Continuous rotation (helical)
    STEP_AND_SHOOT = "step_shoot"  # Discrete angular steps
    VARIABLE_SPEED = "variable"    # ECG-gated variable speed


@dataclass
class GantryGeometry:
    """
    CT gantry geometry parameters.
    """

    # Source-detector distances
    source_isocenter_distance: float = 570.0   # mm (SID)
    detector_isocenter_distance: float = 470.0  # mm (DID)

    # Fan beam parameters
    fan_angle: float = 52.0         # degrees
    cone_angle: float = 16.0        # degrees (for wide-area detectors)

    # Gantry dimensions
    bore_diameter: float = 700.0    # mm
    gantry_outer_diameter: float = 1800.0  # mm

    @property
    def source_detector_distance(self) -> float:
        """Source to detector distance (SDD)."""
        return self.source_isocenter_distance + self.detector_isocenter_distance

    @property
    def magnification(self) -> float:
        """Geometric magnification factor at isocenter."""
        return self.source_detector_distance / self.source_isocenter_distance

    def source_position(self, angle: float) -> Tuple[float, float, float]:
        """
        Calculate source position for given gantry angle.

        Args:
            angle: Gantry rotation angle in radians

        Returns:
            (x, y, z) position in mm
        """
        x = self.source_isocenter_distance * np.cos(angle)
        y = self.source_isocenter_distance * np.sin(angle)
        z = 0.0  # Z-position set by table

        return x, y, z

    def detector_position(self, angle: float,
                         detector_channel: int,
                         n_channels: int) -> Tuple[float, float, float]:
        """
        Calculate detector element position.

        Args:
            angle: Gantry rotation angle in radians
            detector_channel: Channel index
            n_channels: Total number of channels

        Returns:
            (x, y, z) position in mm
        """
        # Detector center opposite to source
        center_angle = angle + np.pi

        # Channel angle offset
        fan_rad = np.deg2rad(self.fan_angle)
        channel_angle = (detector_channel - n_channels / 2) * fan_rad / n_channels

        total_angle = center_angle + channel_angle

        x = self.detector_isocenter_distance * np.cos(total_angle)
        y = self.detector_isocenter_distance * np.sin(total_angle)
        z = 0.0

        return x, y, z


class GantrySystem:
    """
    CT gantry mechanical system with timing control.
    """

    def __init__(self, geometry: GantryGeometry = None,
                 max_rotation_speed: float = 0.25,  # seconds per rotation
                 n_views_per_rotation: int = 1000):
        """
        Initialize gantry system.

        Args:
            geometry: Gantry geometry parameters
            max_rotation_speed: Minimum rotation time in seconds
            n_views_per_rotation: Number of projections per rotation
        """
        self.geometry = geometry or GantryGeometry()
        self.min_rotation_time = max_rotation_speed
        self.n_views = n_views_per_rotation

        # Current state
        self._current_angle = 0.0
        self._angular_velocity = 0.0  # rad/s
        self._is_rotating = False
        self._rotation_mode = RotationMode.CONTINUOUS

        # Timing parameters
        self.view_time = self.min_rotation_time / self.n_views  # seconds per view
        self.angular_step = 2 * np.pi / self.n_views  # radians per view

        # Acceleration/deceleration
        self.max_angular_acceleration = 100.0  # rad/s²
        self.ramp_up_time = 0.5  # seconds to reach full speed

        # Position tracking
        self._view_positions: List[float] = []

    @property
    def rotation_time(self) -> float:
        """Current rotation time in seconds."""
        if self._angular_velocity > 0:
            return 2 * np.pi / self._angular_velocity
        return float('inf')

    @property
    def current_angle(self) -> float:
        """Current gantry angle in radians."""
        return self._current_angle

    @property
    def current_angle_degrees(self) -> float:
        """Current gantry angle in degrees."""
        return np.rad2deg(self._current_angle)

    def set_rotation_speed(self, rotation_time: float) -> bool:
        """
        Set gantry rotation speed.

        Args:
            rotation_time: Desired rotation time in seconds

        Returns:
            True if speed is achievable
        """
        if rotation_time < self.min_rotation_time:
            return False

        self._angular_velocity = 2 * np.pi / rotation_time
        return True

    def start_rotation(self, mode: RotationMode = RotationMode.CONTINUOUS):
        """Start gantry rotation."""
        self._is_rotating = True
        self._rotation_mode = mode
        self._view_positions = []

    def stop_rotation(self):
        """Stop gantry rotation."""
        self._is_rotating = False

    def advance_to_view(self, view_index: int) -> float:
        """
        Advance gantry to specific view position.

        Args:
            view_index: Target view index

        Returns:
            Gantry angle at view position
        """
        self._current_angle = view_index * self.angular_step
        self._current_angle = self._current_angle % (2 * np.pi)

        self._view_positions.append(self._current_angle)
        return self._current_angle

    def generate_view_angles(self, n_rotations: float = 1.0,
                             start_angle: float = 0.0) -> np.ndarray:
        """
        Generate array of view angles for acquisition.

        Args:
            n_rotations: Number of rotations
            start_angle: Starting angle in radians

        Returns:
            Array of view angles
        """
        total_views = int(n_rotations * self.n_views)
        angles = start_angle + np.arange(total_views) * self.angular_step

        return angles

    def view_timing(self, n_views: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate timing for each view.

        Args:
            n_views: Number of views

        Returns:
            Tuple of (view_times, view_angles)
        """
        times = np.arange(n_views) * self.view_time
        angles = np.arange(n_views) * self.angular_step

        return times, angles

    def calculate_acquisition_time(self, protocol: Dict) -> float:
        """
        Calculate total acquisition time for a protocol.

        Args:
            protocol: Scan protocol parameters

        Returns:
            Total time in seconds
        """
        # Extract protocol parameters
        rotation_time = protocol.get('rotation_time', self.min_rotation_time)
        n_rotations = protocol.get('n_rotations', 1)
        tube_delay = protocol.get('tube_start_delay', 0.1)

        total_time = tube_delay + n_rotations * rotation_time

        # Add acceleration time if needed
        if protocol.get('include_ramp', True):
            total_time += self.ramp_up_time

        return total_time

    def ecg_gated_timing(self, heart_rate_bpm: float,
                         target_phase: float = 0.75,
                         phase_window: float = 0.10) -> Dict:
        """
        Calculate ECG-gated acquisition timing.

        Args:
            heart_rate_bpm: Heart rate in beats per minute
            target_phase: Target cardiac phase (0-1, 0.75 = late diastole)
            phase_window: Acceptable phase window width

        Returns:
            Dictionary with gating parameters
        """
        rr_interval = 60.0 / heart_rate_bpm  # seconds

        # Target acquisition window
        window_start = (target_phase - phase_window / 2) * rr_interval
        window_end = (target_phase + phase_window / 2) * rr_interval
        window_duration = window_end - window_start

        # Minimum rotation needed for 180° + fan angle
        min_rotation_angle = np.pi + np.deg2rad(self.geometry.fan_angle)
        min_rotation_time = min_rotation_angle / (2 * np.pi) * self.min_rotation_time

        # Check if acquisition fits in window
        fits_in_window = min_rotation_time <= window_duration

        # Calculate number of segments needed
        if fits_in_window:
            n_segments = 1
        else:
            n_segments = int(np.ceil(min_rotation_time / window_duration))

        return {
            'rr_interval_s': rr_interval,
            'target_phase': target_phase,
            'window_duration_s': window_duration,
            'window_start_s': window_start,
            'min_rotation_time_s': min_rotation_time,
            'single_segment_possible': fits_in_window,
            'n_segments': n_segments,
            'temporal_resolution_s': window_duration / n_segments,
        }


class ScanTiming:
    """
    Precise timing control for CT acquisition.
    """

    def __init__(self, gantry: GantrySystem):
        """
        Initialize scan timing controller.

        Args:
            gantry: Associated gantry system
        """
        self.gantry = gantry

        # Timing precision
        self.clock_frequency = 1e6  # 1 MHz timing clock
        self.trigger_jitter = 1e-6  # 1 μs jitter

        # Synchronization
        self._tube_trigger_offset = 0.0
        self._detector_trigger_offset = 0.0

    def calculate_tube_detector_sync(self, view_angle: float) -> Dict:
        """
        Calculate tube firing and detector readout synchronization.

        Args:
            view_angle: Current view angle

        Returns:
            Timing parameters dictionary
        """
        # View time
        view_time = self.gantry.view_time

        # Tube firing timing (beginning of view)
        tube_fire_time = 0.0

        # Detector integration window
        integration_start = tube_fire_time + 10e-6  # 10 μs delay
        integration_time = view_time * 0.8  # 80% duty cycle

        # Readout timing
        readout_start = integration_start + integration_time
        readout_duration = view_time * 0.15

        return {
            'view_angle_rad': view_angle,
            'view_time_s': view_time,
            'tube_fire_time_s': tube_fire_time,
            'integration_start_s': integration_start,
            'integration_time_s': integration_time,
            'readout_start_s': readout_start,
            'readout_duration_s': readout_duration,
            'dead_time_s': view_time - integration_time - readout_duration,
        }

    def generate_timing_diagram(self, n_views: int = 10) -> Dict:
        """
        Generate timing diagram for acquisition sequence.

        Args:
            n_views: Number of views to include

        Returns:
            Dictionary with timing arrays for each signal
        """
        view_time = self.gantry.view_time
        dt = 1e-6  # 1 μs resolution

        total_time = n_views * view_time
        n_samples = int(total_time / dt)

        times = np.arange(n_samples) * dt

        # Initialize signals
        tube_trigger = np.zeros(n_samples)
        detector_integrate = np.zeros(n_samples)
        detector_readout = np.zeros(n_samples)
        gantry_position = np.zeros(n_samples)

        for view in range(n_views):
            view_start = view * view_time
            timing = self.calculate_tube_detector_sync(view * self.gantry.angular_step)

            # Mark trigger points
            trigger_idx = int(view_start / dt)
            if trigger_idx < n_samples:
                tube_trigger[trigger_idx] = 1

            # Integration window
            int_start_idx = int((view_start + timing['integration_start_s']) / dt)
            int_end_idx = int((view_start + timing['integration_start_s'] +
                              timing['integration_time_s']) / dt)
            int_start_idx = min(int_start_idx, n_samples - 1)
            int_end_idx = min(int_end_idx, n_samples - 1)
            detector_integrate[int_start_idx:int_end_idx] = 1

            # Readout window
            read_start_idx = int((view_start + timing['readout_start_s']) / dt)
            read_end_idx = int((view_start + timing['readout_start_s'] +
                               timing['readout_duration_s']) / dt)
            read_start_idx = min(read_start_idx, n_samples - 1)
            read_end_idx = min(read_end_idx, n_samples - 1)
            detector_readout[read_start_idx:read_end_idx] = 1

        # Gantry position (continuous)
        gantry_position = (times * self.gantry._angular_velocity) % (2 * np.pi)

        return {
            'time_s': times,
            'tube_trigger': tube_trigger,
            'detector_integrate': detector_integrate,
            'detector_readout': detector_readout,
            'gantry_angle_rad': gantry_position,
        }
