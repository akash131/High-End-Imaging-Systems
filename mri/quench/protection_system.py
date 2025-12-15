"""
Quench Protection System for Superconducting MRI Magnets.

Implements quench detection, protection circuits, and safety analysis
for superconducting magnet systems.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field
from enum import Enum


class QuenchCause(Enum):
    """Causes of magnet quench events."""
    THERMAL = "thermal"           # Cryogenic failure
    MECHANICAL = "mechanical"     # Wire motion, training
    ELECTRICAL = "electrical"     # Power supply fault
    MAGNETIC = "magnetic"         # Field disturbance
    EXTERNAL = "external"         # External event (fire, earthquake)
    SPONTANEOUS = "spontaneous"   # Unknown cause


class ProtectionMode(Enum):
    """Quench protection activation modes."""
    ACTIVE = "active"       # Heater-induced quench spreading
    PASSIVE = "passive"     # Dump resistor / diodes
    COUPLED = "coupled"     # Inductively coupled secondary
    HYBRID = "hybrid"       # Combination of methods


@dataclass
class QuenchEvent:
    """
    Records details of a quench event.
    """

    timestamp: float               # Time of quench initiation (s)
    cause: QuenchCause = QuenchCause.SPONTANEOUS
    initial_zone: str = "unknown"  # Coil section where quench started

    # Event progression
    propagation_velocity: float = 10.0  # m/s (typical for NbTi)
    peak_temperature: float = 0.0       # K
    peak_voltage: float = 0.0           # V
    energy_dissipated: float = 0.0      # J

    # Timing
    detection_time: float = 0.0         # Time to detect (s)
    protection_time: float = 0.0        # Time for protection action (s)
    total_duration: float = 0.0         # Total event duration (s)

    # Outcome
    damage_assessment: str = "none"


@dataclass
class QuenchDetector:
    """
    Quench detection sensor configuration.
    """

    detector_type: str = "voltage_tap"  # voltage_tap, fiber_optic, acoustic
    location: str = "coil_section_1"
    threshold: float = 100e-3           # Detection threshold (V for voltage tap)
    response_time: float = 10e-3        # Response time (s)

    # Voltage tap specific
    tap_separation: float = 1.0         # meters of wire between taps

    def detect_quench(self, voltage: float, current: float,
                      di_dt: float = 0.0) -> bool:
        """
        Check if quench condition is detected.

        Args:
            voltage: Measured voltage between taps
            current: Operating current
            di_dt: Rate of current change

        Returns:
            True if quench detected
        """
        if self.detector_type == "voltage_tap":
            # Compensate for inductive voltage
            # Resistive voltage = V_total - L * dI/dt
            inductance_estimate = 1e-6 * self.tap_separation  # Rough estimate
            resistive_voltage = abs(voltage - inductance_estimate * di_dt)

            return resistive_voltage > self.threshold

        return False


@dataclass
class QuenchHeater:
    """
    Quench protection heater configuration.
    """

    location: str = "coil_section_1"
    power_density: float = 50.0         # W/cm² during activation
    coverage_fraction: float = 0.5      # Fraction of coil covered
    activation_delay: float = 5e-3      # Delay after detection (s)

    # Heater strip properties
    strip_resistance: float = 10.0      # Ω
    strip_area: float = 100e-4          # m² per strip
    num_strips: int = 8

    # Power supply
    capacitor_voltage: float = 400      # V
    capacitor_bank: float = 10e-3       # F

    @property
    def total_energy(self) -> float:
        """Total energy available for heating."""
        return 0.5 * self.capacitor_bank * self.capacitor_voltage**2

    @property
    def heating_time_constant(self) -> float:
        """RC time constant for heater discharge."""
        return self.strip_resistance * self.capacitor_bank

    def quench_propagation_time(self, coil_length: float,
                                propagation_velocity: float = 10.0) -> float:
        """
        Calculate time for quench to spread across coil.

        With heaters, effective propagation is much faster.

        Args:
            coil_length: Length of coil section in meters
            propagation_velocity: Natural propagation velocity

        Returns:
            Time for full coil quench in seconds
        """
        # With heaters, quench spreads from multiple points
        # Effective length between heater strips
        effective_length = coil_length * (1 - self.coverage_fraction) / self.num_strips

        return effective_length / propagation_velocity


class DumpResistor:
    """
    External dump resistor for energy extraction.
    """

    def __init__(self, resistance: float = 0.1,
                 max_voltage: float = 1000,
                 max_energy: float = 10e6):
        """
        Initialize dump resistor.

        Args:
            resistance: Resistance value in Ohms
            max_voltage: Maximum voltage rating
            max_energy: Maximum energy capacity in Joules
        """
        self.resistance = resistance
        self.max_voltage = max_voltage
        self.max_energy = max_energy

    def extraction_time_constant(self, inductance: float) -> float:
        """
        Calculate L/R time constant for energy extraction.

        Args:
            inductance: Magnet inductance in H

        Returns:
            Time constant in seconds
        """
        return inductance / self.resistance

    def max_initial_current(self) -> float:
        """Maximum current at dump initiation (limited by voltage)."""
        return self.max_voltage / self.resistance

    def energy_deposition(self, inductance: float, initial_current: float,
                         time: float) -> Tuple[float, float]:
        """
        Calculate energy deposited in resistor and magnet.

        Args:
            inductance: Magnet inductance
            initial_current: Current at dump initiation
            time: Time after dump initiation

        Returns:
            Tuple of (energy_in_resistor, energy_in_magnet)
        """
        tau = self.extraction_time_constant(inductance)
        total_energy = 0.5 * inductance * initial_current**2

        # Current decay: I(t) = I0 * exp(-t/τ)
        current = initial_current * np.exp(-time / tau)
        remaining_energy = 0.5 * inductance * current**2

        extracted_energy = total_energy - remaining_energy

        return extracted_energy, remaining_energy


class QuenchProtectionSystem:
    """
    Complete quench protection system for MRI magnet.

    Coordinates detection, protection activation, and safety response.
    """

    def __init__(self, magnet_inductance: float,
                 operating_current: float,
                 protection_mode: ProtectionMode = ProtectionMode.HYBRID):
        """
        Initialize quench protection system.

        Args:
            magnet_inductance: Total magnet inductance in H
            operating_current: Normal operating current in A
            protection_mode: Protection strategy
        """
        self.inductance = magnet_inductance
        self.operating_current = operating_current
        self.protection_mode = protection_mode

        # Stored energy
        self.stored_energy = 0.5 * magnet_inductance * operating_current**2

        # Detection system
        self.detectors: List[QuenchDetector] = []
        self._setup_default_detectors()

        # Protection components
        self.heaters: List[QuenchHeater] = []
        self.dump_resistor: Optional[DumpResistor] = None
        self._setup_protection()

        # Event history
        self.quench_history: List[QuenchEvent] = []

        # System state
        self._is_armed = True
        self._protection_activated = False

    def _setup_default_detectors(self):
        """Setup default quench detection configuration."""
        # Voltage taps on each coil section
        for i in range(4):
            self.detectors.append(QuenchDetector(
                detector_type="voltage_tap",
                location=f"coil_section_{i+1}",
                threshold=100e-3,  # 100 mV threshold
                response_time=10e-3,
            ))

    def _setup_protection(self):
        """Setup protection components based on mode."""
        if self.protection_mode in [ProtectionMode.ACTIVE, ProtectionMode.HYBRID]:
            # Quench heaters
            for i in range(4):
                self.heaters.append(QuenchHeater(
                    location=f"coil_section_{i+1}",
                    power_density=50.0,
                    coverage_fraction=0.5,
                ))

        if self.protection_mode in [ProtectionMode.PASSIVE, ProtectionMode.HYBRID]:
            # Dump resistor
            # Size to limit voltage below 1000V and extract energy
            r_min = 1000 / self.operating_current
            self.dump_resistor = DumpResistor(
                resistance=max(r_min, 0.05),
                max_voltage=1000,
                max_energy=self.stored_energy * 2,
            )

    def simulate_quench(self, cause: QuenchCause = QuenchCause.SPONTANEOUS,
                        initial_zone: str = "coil_section_1") -> QuenchEvent:
        """
        Simulate a quench event and protection response.

        Args:
            cause: Cause of quench
            initial_zone: Where quench initiates

        Returns:
            QuenchEvent with full details
        """
        event = QuenchEvent(
            timestamp=0.0,
            cause=cause,
            initial_zone=initial_zone,
        )

        # Detection phase
        detection_delay = min(d.response_time for d in self.detectors)
        event.detection_time = detection_delay

        # Protection activation
        if self.protection_mode in [ProtectionMode.ACTIVE, ProtectionMode.HYBRID]:
            heater_delay = min(h.activation_delay for h in self.heaters)
            event.protection_time = detection_delay + heater_delay

        # Calculate peak conditions
        event.peak_temperature = self._calculate_peak_temperature(event)
        event.peak_voltage = self._calculate_peak_voltage(event)
        event.energy_dissipated = self.stored_energy

        # Total event duration
        if self.dump_resistor:
            tau = self.dump_resistor.extraction_time_constant(self.inductance)
            event.total_duration = 5 * tau  # 5 time constants for ~99% extraction
        else:
            event.total_duration = event.protection_time + 1.0  # Estimate

        # Assess damage
        event.damage_assessment = self._assess_damage(event)

        self.quench_history.append(event)
        return event

    def _calculate_peak_temperature(self, event: QuenchEvent) -> float:
        """
        Calculate peak conductor temperature during quench.

        Uses adiabatic approximation for worst-case estimate.

        Args:
            event: Quench event parameters

        Returns:
            Peak temperature in Kelvin
        """
        # Adiabatic heating: ∫I²dt / A² = ∫ρ(T)/C(T) dT
        # Simplified using average properties

        # Wire cross-section (typical for MRI magnet wire)
        wire_area = 3e-6  # m²
        wire_volume_per_meter = wire_area  # m³/m

        # If heaters work, quench spreads quickly
        if self.heaters:
            effective_length = 100  # m (order of magnitude)
        else:
            # Natural propagation - localized heating
            effective_length = event.propagation_velocity * event.detection_time

        volume = wire_volume_per_meter * max(effective_length, 1)

        # Energy deposited before extraction
        if self.dump_resistor:
            tau = self.dump_resistor.extraction_time_constant(self.inductance)
            energy_in_magnet = self.stored_energy * (1 - np.exp(-event.protection_time / tau))
        else:
            energy_in_magnet = self.stored_energy * 0.3  # Estimate with heaters

        # Temperature rise: ΔT = E / (m * Cp)
        # Copper specific heat ~385 J/kg/K, density ~8900 kg/m³
        copper_cp = 385
        copper_density = 8900
        mass = volume * copper_density

        delta_t = energy_in_magnet / (mass * copper_cp)

        return 4.2 + delta_t  # Starting from 4.2K

    def _calculate_peak_voltage(self, event: QuenchEvent) -> float:
        """
        Calculate peak voltage during quench.

        Args:
            event: Quench event parameters

        Returns:
            Peak voltage in Volts
        """
        if self.dump_resistor:
            # Voltage across dump resistor
            return self.operating_current * self.dump_resistor.resistance
        else:
            # Internal voltage from quench resistance
            # Estimate based on normal zone growth
            quench_resistance = 0.1  # Typical developing resistance
            return self.operating_current * quench_resistance

    def _assess_damage(self, event: QuenchEvent) -> str:
        """
        Assess potential damage from quench event.

        Args:
            event: Quench event details

        Returns:
            Damage assessment string
        """
        if event.peak_temperature > 300:
            return "severe - potential coil damage"
        elif event.peak_temperature > 150:
            return "moderate - inspection required"
        elif event.peak_temperature > 80:
            return "minor - thermal cycle logged"
        else:
            return "none - within design limits"

    def calculate_hot_spot_temperature(self, detection_delay: float,
                                        dump_time_constant: float) -> float:
        """
        Calculate hot spot temperature using MIITs analysis.

        MIITs = ∫I²dt = function of final temperature

        Args:
            detection_delay: Time to detect quench
            dump_time_constant: L/R time constant

        Returns:
            Estimated hot spot temperature in K
        """
        # MIITs integral: ∫I²dt from 0 to ∞
        # For exponential decay: I0² * τ / 2

        miits = self.operating_current**2 * (
            detection_delay +
            dump_time_constant * 0.5
        )

        # MIITs to temperature (empirical for NbTi/Cu composite)
        # Typical: 10^6 A²s corresponds to ~100K rise
        miits_per_100k = 1e6  # A²s

        delta_t = miits / miits_per_100k * 100

        return 4.2 + delta_t

    def get_protection_summary(self) -> Dict:
        """Get summary of protection system configuration and status."""
        summary = {
            'stored_energy_MJ': self.stored_energy / 1e6,
            'operating_current_A': self.operating_current,
            'inductance_H': self.inductance,
            'protection_mode': self.protection_mode.value,
            'num_detectors': len(self.detectors),
            'num_heaters': len(self.heaters),
            'has_dump_resistor': self.dump_resistor is not None,
            'is_armed': self._is_armed,
            'quench_count': len(self.quench_history),
        }

        if self.dump_resistor:
            summary['dump_resistance_Ohm'] = self.dump_resistor.resistance
            summary['dump_voltage_max_V'] = self.dump_resistor.max_voltage
            summary['extraction_time_constant_s'] = \
                self.dump_resistor.extraction_time_constant(self.inductance)

        # Calculate worst-case hot spot temperature
        detection_delay = max(d.response_time for d in self.detectors)
        if self.dump_resistor:
            tau = self.dump_resistor.extraction_time_constant(self.inductance)
        else:
            tau = 1.0  # Estimate for heater-only protection

        summary['worst_case_hot_spot_K'] = self.calculate_hot_spot_temperature(
            detection_delay, tau
        )

        return summary
