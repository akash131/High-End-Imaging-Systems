"""
MR-Compatible PET Detector Design.

Addresses the extreme challenges of operating PET detectors
in high magnetic fields and RF environments.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum


class ShieldingType(Enum):
    """Types of electromagnetic shielding."""
    RF_ONLY = "rf_only"           # RF shielding for PET electronics
    GRADIENT = "gradient"          # Gradient-induced eddy current shielding
    COMBINED = "combined"          # Both RF and gradient shielding
    CARBON_FIBER = "carbon_fiber"  # Non-metallic shielding approach


@dataclass
class ShieldingDesign:
    """Electromagnetic shielding design parameters."""

    shielding_type: ShieldingType = ShieldingType.COMBINED

    # RF shielding
    rf_shield_material: str = "copper"
    rf_shield_thickness_um: float = 10.0
    rf_attenuation_db: float = 80.0

    # Gradient shielding
    gradient_shield_material: str = "copper_mesh"
    gradient_shield_conductivity: float = 5.8e7  # S/m
    eddy_current_compensation: float = 0.95

    # Physical
    total_thickness_mm: float = 2.0
    weight_per_module_g: float = 50.0


class MRCompatiblePET:
    """
    MR-compatible PET detector module.

    Uses SiPM photodetectors (PMTs cannot operate in B0 field)
    and includes comprehensive electromagnetic shielding.
    """

    def __init__(self, b0_field: float = 3.0,
                 shielding: ShieldingDesign = None):
        """
        Initialize MR-compatible PET detector.

        Args:
            b0_field: MRI main magnetic field strength in Tesla
            shielding: Shielding design parameters
        """
        self.b0_field = b0_field
        self.shielding = shielding or ShieldingDesign()

        # SiPM behavior in magnetic field
        self._configure_sipm_in_field()

        # Temperature management (critical in MRI bore)
        self.operating_temperature = 20.0  # °C target
        self.max_temperature = 40.0  # °C limit

        # Electronics timing
        self.clock_frequency = 200e6  # Hz
        self.timestamp_resolution = 25e-12  # 25 ps

    def _configure_sipm_in_field(self):
        """Configure SiPM parameters for operation in magnetic field."""
        # SiPMs are largely insensitive to magnetic fields
        # but there are small effects

        # Gain shift (typically <5% at 3T)
        self.sipm_gain_shift = 1.0 + 0.02 * (self.b0_field / 3.0)

        # Dark count rate (slightly affected by Lorentz force on carriers)
        self.dcr_increase_factor = 1.0 + 0.01 * self.b0_field

        # Timing unaffected
        self.timing_jitter_increase = 0.0

    def calculate_rf_shielding_effectiveness(self, frequency: float) -> float:
        """
        Calculate RF shielding effectiveness at given frequency.

        Args:
            frequency: RF frequency in Hz

        Returns:
            Shielding effectiveness in dB
        """
        # Skin depth calculation
        mu0 = 4 * np.pi * 1e-7
        conductivity = 5.8e7  # Copper

        if self.shielding.rf_shield_material == "copper":
            sigma = conductivity
        else:
            sigma = conductivity * 0.5  # Approximate for other materials

        skin_depth = np.sqrt(2 / (2 * np.pi * frequency * mu0 * sigma))

        # Shielding effectiveness
        thickness_m = self.shielding.rf_shield_thickness_um * 1e-6
        se = 20 * np.log10(np.exp(thickness_m / skin_depth))

        return se

    def calculate_gradient_coupling(self, gradient_slew_rate: float,
                                     coil_area: float) -> float:
        """
        Calculate induced voltage from gradient switching.

        Args:
            gradient_slew_rate: Gradient slew rate in T/m/s
            coil_area: Effective loop area in m²

        Returns:
            Induced voltage in V
        """
        # V = -dΦ/dt = -A × dB/dt
        # For a loop at radius r from isocenter
        # dB/dt ≈ r × slew_rate

        typical_radius = 0.25  # m (detector position)
        db_dt = typical_radius * gradient_slew_rate

        induced_voltage = coil_area * db_dt

        # With shielding, reduced by compensation factor
        return induced_voltage * (1 - self.shielding.eddy_current_compensation)

    def temperature_model(self, power_dissipation: float,
                          cooling_capacity: float,
                          ambient_temp: float = 20.0) -> float:
        """
        Calculate equilibrium temperature.

        Args:
            power_dissipation: Heat generated in watts
            cooling_capacity: Cooling power in W/°C
            ambient_temp: Ambient temperature in MRI bore

        Returns:
            Equilibrium temperature in °C
        """
        if cooling_capacity <= 0:
            return float('inf')

        delta_t = power_dissipation / cooling_capacity
        return ambient_temp + delta_t

    def check_mri_compatibility(self) -> Dict:
        """
        Verify MRI compatibility of the detector design.

        Returns:
            Compatibility report dictionary
        """
        issues = []
        warnings = []

        # Check RF shielding at Larmor frequency
        larmor_freq = 42.577e6 * self.b0_field  # Hz
        rf_shielding = self.calculate_rf_shielding_effectiveness(larmor_freq)

        if rf_shielding < 60:
            issues.append(f"Insufficient RF shielding: {rf_shielding:.1f} dB < 60 dB required")
        elif rf_shielding < 80:
            warnings.append(f"RF shielding marginal: {rf_shielding:.1f} dB")

        # Check for ferromagnetic materials
        # (In real design, this would check material database)
        if self.shielding.rf_shield_material not in ['copper', 'aluminum', 'carbon_fiber']:
            warnings.append("Verify shield material is non-magnetic")

        # Check eddy current compensation
        if self.shielding.eddy_current_compensation < 0.9:
            issues.append("Eddy current compensation insufficient")

        return {
            'compatible': len(issues) == 0,
            'issues': issues,
            'warnings': warnings,
            'rf_shielding_db': rf_shielding,
            'larmor_frequency_MHz': larmor_freq / 1e6,
            'sipm_gain_shift_percent': (self.sipm_gain_shift - 1) * 100,
        }

    def process_event_in_field(self, raw_signal: float,
                                timestamp: float,
                                rf_pulse_active: bool = False,
                                gradient_active: bool = False) -> Optional[Dict]:
        """
        Process PET event with MRI interference considerations.

        Args:
            raw_signal: Raw detector signal
            timestamp: Event timestamp
            rf_pulse_active: Whether MRI RF pulse is active
            gradient_active: Whether MRI gradients are active

        Returns:
            Processed event dictionary, or None if rejected
        """
        # Apply gain correction for magnetic field effect
        corrected_signal = raw_signal / self.sipm_gain_shift

        # Check for RF interference
        if rf_pulse_active:
            # During RF, events may be unreliable
            # Could implement deadtime or flag for lower confidence
            pass

        # Check for gradient-induced artifacts
        if gradient_active:
            # Gradient switching can induce noise
            # Increase energy threshold
            energy_threshold_factor = 1.1
        else:
            energy_threshold_factor = 1.0

        # Energy validation
        energy_kev = self._signal_to_energy(corrected_signal)

        if 400 < energy_kev < 650:  # Typical 511 keV window
            return {
                'timestamp': timestamp,
                'energy_kev': energy_kev,
                'corrected_signal': corrected_signal,
                'rf_flag': rf_pulse_active,
                'gradient_flag': gradient_active,
                'valid': True,
            }
        return None

    def _signal_to_energy(self, signal: float) -> float:
        """Convert signal to energy in keV."""
        # Calibration factor (would be determined experimentally)
        calibration = 0.511  # keV per signal unit (placeholder)
        return signal * calibration

    def get_specifications(self) -> Dict:
        """Get detector module specifications."""
        return {
            'b0_field_T': self.b0_field,
            'photodetector': 'SiPM',
            'shielding_type': self.shielding.shielding_type.value,
            'rf_attenuation_db': self.shielding.rf_attenuation_db,
            'eddy_current_compensation': self.shielding.eddy_current_compensation,
            'sipm_gain_shift_percent': (self.sipm_gain_shift - 1) * 100,
            'timestamp_resolution_ps': self.timestamp_resolution * 1e12,
            'max_operating_temp_C': self.max_temperature,
            'mri_compatible': self.check_mri_compatibility()['compatible'],
        }
