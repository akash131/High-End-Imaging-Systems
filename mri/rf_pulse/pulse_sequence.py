"""
RF Pulse Sequence Engineering.

Implements RF pulse design including hard pulses, shaped pulses,
adiabatic pulses, and complete pulse sequence timing.
"""

import numpy as np
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass, field
from enum import Enum


class PulseType(Enum):
    """Types of RF pulses."""
    HARD = "hard"               # Rectangular pulse
    SINC = "sinc"               # Sinc-shaped (slice selective)
    GAUSSIAN = "gaussian"        # Gaussian envelope
    HAMMING_SINC = "hamming_sinc"  # Windowed sinc
    SLR = "slr"                  # Shinnar-Le Roux optimized
    ADIABATIC = "adiabatic"      # Adiabatic passage
    VERSE = "verse"              # Variable-rate selective excitation
    SPECTRAL_SPATIAL = "spectral_spatial"  # Fat/water selective


@dataclass
class RFPulse:
    """
    Single RF pulse with shape and timing information.
    """

    pulse_type: PulseType = PulseType.SINC
    flip_angle: float = 90.0      # degrees
    duration: float = 2e-3        # seconds
    bandwidth: float = 2000.0     # Hz
    phase: float = 0.0            # degrees (0 = x, 90 = y)

    # Slice selection parameters
    slice_thickness: float = 5e-3  # meters
    slice_select_gradient: float = 0.0  # T/m (calculated)

    # Pulse shape (sampled)
    _b1_real: np.ndarray = field(default=None, repr=False)
    _b1_imag: np.ndarray = field(default=None, repr=False)
    _time: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        """Generate pulse shape after initialization."""
        self._generate_pulse_shape()
        self._calculate_slice_gradient()

    def _generate_pulse_shape(self, n_samples: int = 256):
        """Generate the RF pulse envelope."""
        self._time = np.linspace(-self.duration/2, self.duration/2, n_samples)

        if self.pulse_type == PulseType.HARD:
            envelope = np.ones(n_samples)

        elif self.pulse_type == PulseType.SINC:
            # Time-bandwidth product determines number of lobes
            tbw = self.duration * self.bandwidth
            t_normalized = self._time * self.bandwidth
            envelope = np.sinc(t_normalized)

        elif self.pulse_type == PulseType.GAUSSIAN:
            sigma = self.duration / 6  # 3-sigma width
            envelope = np.exp(-self._time**2 / (2 * sigma**2))

        elif self.pulse_type == PulseType.HAMMING_SINC:
            tbw = self.duration * self.bandwidth
            t_normalized = self._time * self.bandwidth
            sinc_part = np.sinc(t_normalized)
            # Hamming window
            hamming = 0.54 + 0.46 * np.cos(2 * np.pi * self._time / self.duration)
            envelope = sinc_part * hamming

        elif self.pulse_type == PulseType.ADIABATIC:
            # Hyperbolic secant pulse (HS1)
            beta = 5.0  # Truncation factor
            mu = 4.9    # Phase modulation parameter

            t_norm = self._time / (self.duration / 2)
            envelope = 1 / np.cosh(beta * t_norm)
            phase_mod = mu * beta * np.tanh(beta * t_norm)

            self._b1_real = envelope * np.cos(phase_mod)
            self._b1_imag = envelope * np.sin(phase_mod)

            # Apply RF phase
            phase_rad = np.deg2rad(self.phase)
            b1_complex = (self._b1_real + 1j * self._b1_imag) * np.exp(1j * phase_rad)
            self._b1_real = np.real(b1_complex)
            self._b1_imag = np.imag(b1_complex)
            return

        else:
            envelope = np.ones(n_samples)

        # Scale envelope for desired flip angle
        gamma = 42.577e6  # Hz/T
        dt = self._time[1] - self._time[0]
        integral = np.sum(envelope) * dt
        scale = np.deg2rad(self.flip_angle) / (2 * np.pi * gamma * integral)
        envelope *= scale

        # Apply RF phase
        phase_rad = np.deg2rad(self.phase)
        self._b1_real = envelope * np.cos(phase_rad)
        self._b1_imag = envelope * np.sin(phase_rad)

    def _calculate_slice_gradient(self):
        """Calculate slice-select gradient for given slice thickness."""
        gamma = 42.577e6  # Hz/T

        if self.slice_thickness > 0:
            # G = BW / (γ * slice_thickness)
            self.slice_select_gradient = self.bandwidth / (gamma * self.slice_thickness)

    @property
    def b1_amplitude(self) -> np.ndarray:
        """Get B1 amplitude envelope in Tesla."""
        return np.sqrt(self._b1_real**2 + self._b1_imag**2)

    @property
    def b1_complex(self) -> np.ndarray:
        """Get complex B1 waveform."""
        return self._b1_real + 1j * self._b1_imag

    @property
    def peak_b1(self) -> float:
        """Peak B1 amplitude in μT."""
        return np.max(self.b1_amplitude) * 1e6

    @property
    def sar_factor(self) -> float:
        """
        Relative SAR factor (proportional to integral of B1²).

        Returns:
            Normalized SAR factor relative to hard pulse
        """
        dt = self._time[1] - self._time[0]
        b1_integral = np.sum(self.b1_amplitude**2) * dt

        # Normalize to equivalent hard pulse
        hard_pulse_integral = (np.deg2rad(self.flip_angle) / (2 * np.pi * 42.577e6))**2 * self.duration

        return b1_integral / hard_pulse_integral if hard_pulse_integral > 0 else 1.0

    def sample(self, dt: float = 10e-6) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Resample pulse at specified interval.

        Args:
            dt: Sampling interval in seconds

        Returns:
            Tuple of (time, B1_real, B1_imag)
        """
        n_new = int(self.duration / dt)
        t_new = np.linspace(-self.duration/2, self.duration/2, n_new)

        b1_real_new = np.interp(t_new, self._time, self._b1_real)
        b1_imag_new = np.interp(t_new, self._time, self._b1_imag)

        return t_new, b1_real_new, b1_imag_new


class RFPulseSequence:
    """
    Complete MRI pulse sequence with RF pulses, gradients, and timing.
    """

    def __init__(self, name: str = "custom"):
        """
        Initialize pulse sequence.

        Args:
            name: Sequence name
        """
        self.name = name
        self.events: List[Dict] = []  # List of sequence events
        self.parameters: Dict = {
            'TR': 0.0,   # Repetition time (s)
            'TE': 0.0,   # Echo time (s)
            'TI': 0.0,   # Inversion time (s)
            'FA': 90.0,  # Flip angle (degrees)
        }

    def add_rf_pulse(self, pulse: RFPulse, time: float,
                     slice_select: bool = True):
        """
        Add an RF pulse to the sequence.

        Args:
            pulse: RF pulse object
            time: Start time in seconds
            slice_select: Whether to include slice-select gradient
        """
        event = {
            'type': 'rf',
            'start_time': time,
            'duration': pulse.duration,
            'pulse': pulse,
            'slice_select': slice_select,
        }
        self.events.append(event)

    def add_gradient(self, axis: str, amplitude: float,
                     duration: float, time: float):
        """
        Add a gradient event.

        Args:
            axis: Gradient axis ('x', 'y', 'z')
            amplitude: Gradient amplitude in mT/m
            duration: Gradient duration in seconds
            time: Start time in seconds
        """
        event = {
            'type': 'gradient',
            'axis': axis,
            'start_time': time,
            'duration': duration,
            'amplitude': amplitude,
        }
        self.events.append(event)

    def add_adc(self, n_samples: int, dwell_time: float, time: float):
        """
        Add ADC (data acquisition) event.

        Args:
            n_samples: Number of samples
            dwell_time: Time between samples in seconds
            time: Start time in seconds
        """
        event = {
            'type': 'adc',
            'start_time': time,
            'duration': n_samples * dwell_time,
            'n_samples': n_samples,
            'dwell_time': dwell_time,
        }
        self.events.append(event)

    def add_delay(self, duration: float, time: float):
        """Add a delay period."""
        event = {
            'type': 'delay',
            'start_time': time,
            'duration': duration,
        }
        self.events.append(event)

    def calculate_te(self) -> float:
        """Calculate echo time from sequence events."""
        rf_times = [e['start_time'] + e['duration']/2
                   for e in self.events if e['type'] == 'rf']
        adc_times = [e['start_time'] + e['duration']/2
                    for e in self.events if e['type'] == 'adc']

        if rf_times and adc_times:
            return adc_times[0] - rf_times[0]
        return 0.0

    def calculate_sar(self, body_weight_kg: float = 70,
                      tr: Optional[float] = None) -> float:
        """
        Calculate specific absorption rate (SAR).

        Simplified SAR calculation based on RF power and TR.

        Args:
            body_weight_kg: Patient body weight
            tr: Repetition time (uses self.parameters['TR'] if None)

        Returns:
            SAR in W/kg
        """
        if tr is None:
            tr = self.parameters['TR']

        if tr <= 0:
            return 0.0

        # Sum RF power over all pulses in TR
        total_rf_energy = 0.0

        for event in self.events:
            if event['type'] == 'rf':
                pulse = event['pulse']
                dt = pulse._time[1] - pulse._time[0]
                b1_squared_integral = np.sum(pulse.b1_amplitude**2) * dt

                # E ∝ ∫B1² dt (simplified, actual depends on coil and body)
                # Using simplified factor for body coil
                conductivity = 0.5  # S/m (typical tissue)
                total_rf_energy += b1_squared_integral * conductivity * 1e6

        # SAR = Energy / (TR * mass)
        return total_rf_energy / tr / body_weight_kg

    @classmethod
    def spin_echo(cls, te: float = 0.015, tr: float = 0.5,
                  slice_thickness: float = 5e-3) -> 'RFPulseSequence':
        """
        Create a basic spin echo sequence.

        Args:
            te: Echo time in seconds
            tr: Repetition time in seconds
            slice_thickness: Slice thickness in meters

        Returns:
            Configured pulse sequence
        """
        seq = cls(name="SpinEcho")
        seq.parameters['TE'] = te
        seq.parameters['TR'] = tr

        # 90° excitation pulse
        excitation = RFPulse(
            pulse_type=PulseType.SINC,
            flip_angle=90,
            duration=2e-3,
            bandwidth=2000,
            slice_thickness=slice_thickness,
        )
        seq.add_rf_pulse(excitation, time=0)

        # 180° refocusing pulse at TE/2
        refocusing = RFPulse(
            pulse_type=PulseType.SINC,
            flip_angle=180,
            duration=3e-3,
            bandwidth=1500,
            slice_thickness=slice_thickness,
            phase=90,  # 90° phase for CPMG
        )
        seq.add_rf_pulse(refocusing, time=te/2 - refocusing.duration/2)

        # ADC at TE
        seq.add_adc(n_samples=256, dwell_time=10e-6, time=te - 256*10e-6/2)

        return seq

    @classmethod
    def gradient_echo(cls, te: float = 0.005, tr: float = 0.020,
                      flip_angle: float = 30,
                      slice_thickness: float = 5e-3) -> 'RFPulseSequence':
        """
        Create a basic gradient echo sequence.

        Args:
            te: Echo time in seconds
            tr: Repetition time in seconds
            flip_angle: Flip angle in degrees
            slice_thickness: Slice thickness in meters

        Returns:
            Configured pulse sequence
        """
        seq = cls(name="GradientEcho")
        seq.parameters['TE'] = te
        seq.parameters['TR'] = tr
        seq.parameters['FA'] = flip_angle

        # Low flip angle excitation
        excitation = RFPulse(
            pulse_type=PulseType.SINC,
            flip_angle=flip_angle,
            duration=1e-3,
            bandwidth=3000,
            slice_thickness=slice_thickness,
        )
        seq.add_rf_pulse(excitation, time=0)

        # ADC at TE
        seq.add_adc(n_samples=256, dwell_time=8e-6, time=te - 256*8e-6/2)

        return seq

    @classmethod
    def inversion_recovery(cls, ti: float = 0.200, te: float = 0.015,
                           tr: float = 2.0) -> 'RFPulseSequence':
        """
        Create an inversion recovery sequence.

        Args:
            ti: Inversion time in seconds
            te: Echo time in seconds
            tr: Repetition time in seconds

        Returns:
            Configured pulse sequence
        """
        seq = cls(name="InversionRecovery")
        seq.parameters['TI'] = ti
        seq.parameters['TE'] = te
        seq.parameters['TR'] = tr

        # 180° inversion pulse (adiabatic for uniformity)
        inversion = RFPulse(
            pulse_type=PulseType.ADIABATIC,
            flip_angle=180,
            duration=10e-3,
            bandwidth=1000,
        )
        seq.add_rf_pulse(inversion, time=0)

        # 90° excitation after TI
        excitation = RFPulse(
            pulse_type=PulseType.SINC,
            flip_angle=90,
            duration=2e-3,
            bandwidth=2000,
        )
        seq.add_rf_pulse(excitation, time=ti)

        # 180° refocusing for spin echo readout
        refocusing = RFPulse(
            pulse_type=PulseType.SINC,
            flip_angle=180,
            duration=3e-3,
            bandwidth=1500,
            phase=90,
        )
        seq.add_rf_pulse(refocusing, time=ti + te/2)

        # ADC
        seq.add_adc(n_samples=256, dwell_time=10e-6, time=ti + te)

        return seq

    def get_timing_diagram(self) -> Dict[str, List]:
        """
        Generate timing diagram data for visualization.

        Returns:
            Dictionary with timing data for each channel
        """
        diagram = {
            'rf': [],
            'gz': [],
            'gy': [],
            'gx': [],
            'adc': [],
        }

        for event in self.events:
            if event['type'] == 'rf':
                diagram['rf'].append({
                    'start': event['start_time'],
                    'end': event['start_time'] + event['duration'],
                    'amplitude': event['pulse'].peak_b1,
                    'label': f"{event['pulse'].flip_angle}°",
                })
                if event.get('slice_select'):
                    diagram['gz'].append({
                        'start': event['start_time'],
                        'end': event['start_time'] + event['duration'],
                        'amplitude': event['pulse'].slice_select_gradient * 1000,
                    })

            elif event['type'] == 'gradient':
                channel = f"g{event['axis']}"
                if channel in diagram:
                    diagram[channel].append({
                        'start': event['start_time'],
                        'end': event['start_time'] + event['duration'],
                        'amplitude': event['amplitude'],
                    })

            elif event['type'] == 'adc':
                diagram['adc'].append({
                    'start': event['start_time'],
                    'end': event['start_time'] + event['duration'],
                    'n_samples': event['n_samples'],
                })

        return diagram
