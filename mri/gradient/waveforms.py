"""
Gradient Waveform Generation and Optimization.

Provides gradient pulse shapes for MRI pulse sequences including
trapezoidal, sinusoidal, and optimized waveforms.
"""

import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass
from abc import ABC, abstractmethod
from enum import Enum


class WaveformType(Enum):
    """Types of gradient waveforms."""
    TRAPEZOIDAL = "trapezoidal"
    SINUSOIDAL = "sinusoidal"
    TRIANGULAR = "triangular"
    ARBITRARY = "arbitrary"
    SPIRAL = "spiral"


@dataclass
class GradientLimits:
    """Hardware limits for gradient waveforms."""

    max_amplitude: float = 45.0      # mT/m
    max_slew_rate: float = 200.0     # T/m/s = mT/m/ms
    min_rise_time: float = 0.0       # μs (can be 0 for ideal)


class GradientWaveform(ABC):
    """
    Abstract base class for gradient waveforms.
    """

    def __init__(self, limits: Optional[GradientLimits] = None):
        """
        Initialize gradient waveform.

        Args:
            limits: Hardware gradient limits
        """
        self.limits = limits or GradientLimits()

    @abstractmethod
    def amplitude(self, t: float) -> float:
        """
        Get gradient amplitude at time t.

        Args:
            t: Time in seconds

        Returns:
            Gradient amplitude in mT/m
        """
        pass

    @abstractmethod
    def duration(self) -> float:
        """Get total waveform duration in seconds."""
        pass

    def sample(self, dt: float = 10e-6) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample the waveform at regular intervals.

        Args:
            dt: Sampling interval in seconds

        Returns:
            Tuple of (time array, amplitude array)
        """
        t = np.arange(0, self.duration(), dt)
        g = np.array([self.amplitude(ti) for ti in t])
        return t, g

    def moment(self, order: int = 0) -> float:
        """
        Calculate gradient moment (area under curve).

        M0 = ∫G dt (zeroth moment - determines spatial encoding)
        M1 = ∫G*t dt (first moment - flow sensitivity)

        Args:
            order: Moment order (0, 1, 2, ...)

        Returns:
            Moment value in mT/m * s^(order+1)
        """
        t, g = self.sample()
        dt = t[1] - t[0] if len(t) > 1 else 0

        return np.sum(g * t**order) * dt

    def check_limits(self) -> Tuple[bool, str]:
        """
        Check if waveform satisfies hardware limits.

        Returns:
            Tuple of (is_valid, message)
        """
        t, g = self.sample()

        # Check amplitude
        max_amp = np.max(np.abs(g))
        if max_amp > self.limits.max_amplitude:
            return False, f"Amplitude {max_amp:.1f} exceeds limit {self.limits.max_amplitude}"

        # Check slew rate
        dt = t[1] - t[0] if len(t) > 1 else 1e-6
        slew = np.abs(np.diff(g)) / dt / 1000  # T/m/s
        max_slew = np.max(slew) if len(slew) > 0 else 0

        if max_slew > self.limits.max_slew_rate:
            return False, f"Slew rate {max_slew:.1f} exceeds limit {self.limits.max_slew_rate}"

        return True, "Waveform within limits"


class TrapezoidalGradient(GradientWaveform):
    """
    Trapezoidal gradient waveform.

    Most common gradient shape with ramp-up, flat-top, and ramp-down.
    """

    def __init__(self, amplitude: float, flat_duration: float,
                 ramp_time: Optional[float] = None,
                 limits: Optional[GradientLimits] = None):
        """
        Initialize trapezoidal gradient.

        Args:
            amplitude: Flat-top amplitude in mT/m
            flat_duration: Duration of flat portion in seconds
            ramp_time: Ramp up/down time (calculated from slew rate if None)
            limits: Hardware limits
        """
        super().__init__(limits)

        self.flat_amplitude = amplitude
        self.flat_duration = flat_duration

        # Calculate ramp time if not specified
        if ramp_time is None:
            # Use maximum slew rate
            self.ramp_time = abs(amplitude) / (self.limits.max_slew_rate * 1000)
        else:
            self.ramp_time = ramp_time

        # Verify slew rate is within limits
        actual_slew = abs(amplitude) / self.ramp_time / 1000  # T/m/s
        if actual_slew > self.limits.max_slew_rate:
            self.ramp_time = abs(amplitude) / (self.limits.max_slew_rate * 1000)

    def amplitude(self, t: float) -> float:
        """Get gradient amplitude at time t."""
        if t < 0:
            return 0.0
        elif t < self.ramp_time:
            # Ramp up
            return self.flat_amplitude * t / self.ramp_time
        elif t < self.ramp_time + self.flat_duration:
            # Flat top
            return self.flat_amplitude
        elif t < 2 * self.ramp_time + self.flat_duration:
            # Ramp down
            return self.flat_amplitude * (1 - (t - self.ramp_time - self.flat_duration) / self.ramp_time)
        else:
            return 0.0

    def duration(self) -> float:
        """Total waveform duration."""
        return 2 * self.ramp_time + self.flat_duration

    @property
    def area(self) -> float:
        """Gradient area (M0 moment) in mT/m * s."""
        # Area of trapezoid
        return self.flat_amplitude * (self.flat_duration + self.ramp_time)


class SinusoidalGradient(GradientWaveform):
    """
    Sinusoidal gradient waveform.

    Used in EPI readouts and other applications requiring
    smooth gradient transitions.
    """

    def __init__(self, amplitude: float, period: float,
                 n_cycles: float = 1.0,
                 phase: float = 0.0,
                 limits: Optional[GradientLimits] = None):
        """
        Initialize sinusoidal gradient.

        Args:
            amplitude: Peak amplitude in mT/m
            period: Period of oscillation in seconds
            n_cycles: Number of cycles
            phase: Initial phase in radians
            limits: Hardware limits
        """
        super().__init__(limits)

        self.peak_amplitude = amplitude
        self.period = period
        self.n_cycles = n_cycles
        self.phase = phase

        # Check slew rate (max at zero crossing)
        max_slew = 2 * np.pi * amplitude / period / 1000  # T/m/s
        if max_slew > self.limits.max_slew_rate:
            # Adjust amplitude to meet slew rate limit
            self.peak_amplitude = self.limits.max_slew_rate * period * 1000 / (2 * np.pi)

    def amplitude(self, t: float) -> float:
        """Get gradient amplitude at time t."""
        if t < 0 or t > self.duration():
            return 0.0

        return self.peak_amplitude * np.sin(2 * np.pi * t / self.period + self.phase)

    def duration(self) -> float:
        """Total waveform duration."""
        return self.period * self.n_cycles


class TriangularGradient(GradientWaveform):
    """
    Triangular gradient waveform.

    Linear ramp up and down with no flat top.
    """

    def __init__(self, amplitude: float, total_duration: float,
                 limits: Optional[GradientLimits] = None):
        """
        Initialize triangular gradient.

        Args:
            amplitude: Peak amplitude in mT/m
            total_duration: Total duration in seconds
            limits: Hardware limits
        """
        super().__init__(limits)

        self.peak_amplitude = amplitude
        self.total_duration = total_duration

        # Check slew rate
        slew = 2 * abs(amplitude) / total_duration / 1000  # T/m/s
        if slew > self.limits.max_slew_rate:
            self.total_duration = 2 * abs(amplitude) / self.limits.max_slew_rate / 1000

    def amplitude(self, t: float) -> float:
        """Get gradient amplitude at time t."""
        if t < 0 or t > self.total_duration:
            return 0.0

        half_duration = self.total_duration / 2

        if t < half_duration:
            return self.peak_amplitude * t / half_duration
        else:
            return self.peak_amplitude * (2 - t / half_duration)

    def duration(self) -> float:
        """Total waveform duration."""
        return self.total_duration


class BipolarGradient(GradientWaveform):
    """
    Bipolar (flow-compensated) gradient waveform.

    Positive lobe followed by negative lobe, resulting in
    zero first moment (M1 = 0) for flow compensation.
    """

    def __init__(self, amplitude: float, lobe_duration: float,
                 limits: Optional[GradientLimits] = None):
        """
        Initialize bipolar gradient.

        Args:
            amplitude: Amplitude of each lobe in mT/m
            lobe_duration: Duration of each lobe in seconds
            limits: Hardware limits
        """
        super().__init__(limits)

        self.lobe_amplitude = amplitude
        self.lobe_duration = lobe_duration

        # Create two trapezoidal lobes
        self._positive_lobe = TrapezoidalGradient(amplitude, lobe_duration, limits=limits)
        self._negative_lobe = TrapezoidalGradient(-amplitude, lobe_duration, limits=limits)

    def amplitude(self, t: float) -> float:
        """Get gradient amplitude at time t."""
        positive_dur = self._positive_lobe.duration()

        if t < positive_dur:
            return self._positive_lobe.amplitude(t)
        else:
            return self._negative_lobe.amplitude(t - positive_dur)

    def duration(self) -> float:
        """Total waveform duration."""
        return self._positive_lobe.duration() + self._negative_lobe.duration()


class SpiralGradient(GradientWaveform):
    """
    Spiral gradient waveform for spiral k-space trajectories.

    Generates Gx and Gy waveforms for Archimedean spiral.
    """

    def __init__(self, fov: float, resolution: float,
                 n_interleaves: int = 1,
                 limits: Optional[GradientLimits] = None):
        """
        Initialize spiral gradient.

        Args:
            fov: Field of view in meters
            resolution: Spatial resolution in meters
            n_interleaves: Number of spiral interleaves
            limits: Hardware limits
        """
        super().__init__(limits)

        self.fov = fov
        self.resolution = resolution
        self.n_interleaves = n_interleaves

        # Calculate spiral parameters
        self.kmax = 1 / (2 * resolution)  # Maximum k-space radius
        self._calculate_trajectory()

    def _calculate_trajectory(self):
        """Calculate the spiral trajectory."""
        # Gyromagnetic ratio for protons
        gamma = 42.577e6  # Hz/T

        # Spiral parameters
        n_samples = 4096
        self._t = np.linspace(0, 1, n_samples)

        # Archimedean spiral: k(t) = kmax * t * exp(i * n_turns * 2π * t)
        n_turns = self.kmax * self.fov / self.n_interleaves

        k_radius = self.kmax * self._t
        k_angle = 2 * np.pi * n_turns * self._t

        self._kx = k_radius * np.cos(k_angle)
        self._ky = k_radius * np.sin(k_angle)

        # Calculate gradients from k-space trajectory
        # G = (1/γ) * dk/dt
        dt = 10e-6  # 10 μs dwell time

        self._gx = np.gradient(self._kx) / dt / gamma * 1000  # mT/m
        self._gy = np.gradient(self._ky) / dt / gamma * 1000  # mT/m

        # Apply slew rate constraint
        self._apply_slew_constraint()

        self._duration = len(self._t) * dt

    def _apply_slew_constraint(self):
        """Apply slew rate constraint using time-optimal design."""
        dt = 10e-6
        max_slew = self.limits.max_slew_rate * 1000 / 1e6  # mT/m/μs

        # Simple slew rate limiting (ideally use proper time-optimal algorithm)
        for i in range(1, len(self._gx)):
            dgx = self._gx[i] - self._gx[i-1]
            dgy = self._gy[i] - self._gy[i-1]
            slew = np.sqrt(dgx**2 + dgy**2) / dt

            if slew > max_slew:
                scale = max_slew / slew
                self._gx[i] = self._gx[i-1] + dgx * scale
                self._gy[i] = self._gy[i-1] + dgy * scale

    def amplitude(self, t: float) -> float:
        """Get gradient magnitude at time t."""
        if t < 0 or t > self._duration:
            return 0.0

        idx = int(t / self._duration * len(self._t))
        idx = min(idx, len(self._gx) - 1)

        return np.sqrt(self._gx[idx]**2 + self._gy[idx]**2)

    def amplitude_xy(self, t: float) -> Tuple[float, float]:
        """Get Gx and Gy amplitudes at time t."""
        if t < 0 or t > self._duration:
            return 0.0, 0.0

        idx = int(t / self._duration * len(self._t))
        idx = min(idx, len(self._gx) - 1)

        return self._gx[idx], self._gy[idx]

    def duration(self) -> float:
        """Total waveform duration."""
        return self._duration


class EPIReadoutGradient:
    """
    EPI (Echo Planar Imaging) readout gradient train.

    Generates alternating readout gradients with phase encode blips.
    """

    def __init__(self, n_echoes: int, fov: float, matrix_size: int,
                 limits: Optional[GradientLimits] = None):
        """
        Initialize EPI readout.

        Args:
            n_echoes: Number of echoes (k-space lines)
            fov: Field of view in meters
            matrix_size: Image matrix size
            limits: Hardware limits
        """
        self.n_echoes = n_echoes
        self.fov = fov
        self.matrix_size = matrix_size
        self.limits = limits or GradientLimits()

        # Calculate parameters
        gamma = 42.577e6  # Hz/T
        self.delta_k = 1 / fov  # k-space spacing

        # Readout gradient
        bandwidth = 250e3  # Hz (typical)
        self.readout_amplitude = bandwidth / (gamma * fov) * 1000  # mT/m

        # Check against limits
        if self.readout_amplitude > self.limits.max_amplitude:
            self.readout_amplitude = self.limits.max_amplitude
            bandwidth = self.readout_amplitude / 1000 * gamma * fov

        self.dwell_time = 1 / bandwidth
        self.readout_duration = matrix_size * self.dwell_time

        # Phase encode blip
        blip_area = self.delta_k / gamma * 1000  # mT/m * s
        self.blip_duration = 0.0002  # 200 μs typical
        self.blip_amplitude = blip_area / self.blip_duration  # mT/m

    def generate_waveforms(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate complete EPI readout waveforms.

        Returns:
            Tuple of (time, Gx_readout, Gy_phase_encode)
        """
        # Time per echo
        ramp_time = self.readout_amplitude / (self.limits.max_slew_rate * 1000)
        echo_time = self.readout_duration + 2 * ramp_time + self.blip_duration

        total_time = self.n_echoes * echo_time
        dt = 10e-6  # 10 μs sampling
        n_samples = int(total_time / dt)

        t = np.linspace(0, total_time, n_samples)
        gx = np.zeros(n_samples)
        gy = np.zeros(n_samples)

        for echo in range(self.n_echoes):
            t_start = echo * echo_time

            # Create trapezoid for this echo
            direction = 1 if echo % 2 == 0 else -1

            for i, ti in enumerate(t):
                t_rel = ti - t_start

                if 0 <= t_rel < ramp_time:
                    gx[i] = direction * self.readout_amplitude * t_rel / ramp_time
                elif ramp_time <= t_rel < ramp_time + self.readout_duration:
                    gx[i] = direction * self.readout_amplitude
                elif ramp_time + self.readout_duration <= t_rel < 2 * ramp_time + self.readout_duration:
                    gx[i] = direction * self.readout_amplitude * \
                            (1 - (t_rel - ramp_time - self.readout_duration) / ramp_time)

                # Phase encode blip at end of readout
                blip_start = 2 * ramp_time + self.readout_duration
                if blip_start <= t_rel < blip_start + self.blip_duration:
                    gy[i] = self.blip_amplitude

        return t, gx, gy

    @property
    def total_duration(self) -> float:
        """Total EPI readout duration."""
        ramp_time = self.readout_amplitude / (self.limits.max_slew_rate * 1000)
        echo_time = self.readout_duration + 2 * ramp_time + self.blip_duration
        return self.n_echoes * echo_time

    @property
    def echo_spacing(self) -> float:
        """Time between echoes."""
        ramp_time = self.readout_amplitude / (self.limits.max_slew_rate * 1000)
        return self.readout_duration + 2 * ramp_time + self.blip_duration
