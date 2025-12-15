"""
Interference Mitigation for PET-MRI Systems.

Addresses bidirectional interference between PET and MRI subsystems.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum


class InterferenceSource(Enum):
    """Sources of interference in PET-MRI."""
    PET_TO_MRI_RF = "pet_rf_emission"      # RF noise from PET electronics
    PET_TO_MRI_EDDY = "pet_eddy_current"   # Eddy currents from PET housing
    MRI_TO_PET_RF = "mri_rf_pulse"         # RF pulses affecting PET
    MRI_TO_PET_GRADIENT = "mri_gradient"   # Gradient switching effects
    THERMAL = "thermal_coupling"            # Heat transfer between systems


@dataclass
class RFShielding:
    """RF shielding parameters for PET-MRI."""

    # Faraday cage for PET electronics
    cage_material: str = "copper"
    cage_thickness_um: float = 10.0

    # Filter specifications
    power_line_filter_db: float = 60.0
    signal_line_filter_db: float = 80.0

    # Feedthrough design
    feedthrough_type: str = "pi_filter"
    feedthrough_cutoff_mhz: float = 10.0

    # Measured performance
    total_rf_attenuation_db: float = 80.0


class InterferenceMitigation:
    """
    Comprehensive interference mitigation for PET-MRI.
    """

    def __init__(self, mri_field_strength: float = 3.0,
                 rf_shielding: RFShielding = None):
        """
        Initialize interference mitigation system.

        Args:
            mri_field_strength: B0 field in Tesla
            rf_shielding: RF shielding configuration
        """
        self.b0 = mri_field_strength
        self.larmor_freq = 42.577e6 * mri_field_strength  # Hz
        self.rf_shielding = rf_shielding or RFShielding()

        # Interference characterization
        self._characterize_interference()

    def _characterize_interference(self):
        """Characterize expected interference levels."""
        # PET electronics RF emission spectrum
        self.pet_clock_freq = 200e6  # Hz
        self.pet_rf_harmonics = [self.pet_clock_freq * n for n in range(1, 10)]

        # Check if PET harmonics near Larmor frequency
        self.harmonic_near_larmor = any(
            abs(h - self.larmor_freq) < 1e6 for h in self.pet_rf_harmonics
        )

        # MRI gradient parameters (typical)
        self.max_gradient_amplitude = 0.045  # T/m
        self.max_slew_rate = 200  # T/m/s

    def calculate_pet_rf_leakage(self, shielding_effectiveness: float) -> float:
        """
        Calculate RF leakage from PET to MRI.

        Args:
            shielding_effectiveness: Shielding in dB

        Returns:
            Leakage level relative to MRI signal (dB)
        """
        # PET electronics nominal RF emission
        pet_emission_dbm = -20  # dBm at source

        # After shielding
        leakage_dbm = pet_emission_dbm - shielding_effectiveness

        # MRI receiver sensitivity
        mri_receiver_sensitivity_dbm = -100  # Typical

        # Signal-to-interference ratio
        return mri_receiver_sensitivity_dbm - leakage_dbm

    def calculate_gradient_induced_current(self, coil_area: float,
                                            coil_resistance: float) -> Dict:
        """
        Calculate gradient-induced eddy currents in PET components.

        Args:
            coil_area: Effective loop area in m²
            coil_resistance: Loop resistance in ohms

        Returns:
            Induced current and power dissipation
        """
        # Maximum dB/dt
        db_dt = 0.25 * self.max_slew_rate  # At 25cm from isocenter

        # Induced EMF
        emf = coil_area * db_dt

        # Induced current
        current = emf / coil_resistance

        # Power dissipation
        power = current**2 * coil_resistance

        return {
            'induced_emf_V': emf,
            'induced_current_A': current,
            'power_dissipation_W': power,
            'heating_concern': power > 0.1,
        }

    def design_rf_filter(self, center_freq: float,
                         bandwidth: float,
                         attenuation: float) -> Dict:
        """
        Design RF filter for signal lines.

        Args:
            center_freq: Center frequency in Hz
            bandwidth: Bandwidth in Hz
            attenuation: Required attenuation in dB

        Returns:
            Filter design parameters
        """
        # Simple LC notch filter design
        # f0 = 1 / (2π√LC)

        q_factor = center_freq / bandwidth
        l = 1e-6  # 1 μH starting point

        # C = 1 / ((2πf)² × L)
        c = 1 / ((2 * np.pi * center_freq)**2 * l)

        # Number of stages for required attenuation
        # Each stage provides ~20 dB at resonance
        n_stages = int(np.ceil(attenuation / 20))

        return {
            'filter_type': 'notch',
            'center_frequency_MHz': center_freq / 1e6,
            'bandwidth_MHz': bandwidth / 1e6,
            'q_factor': q_factor,
            'inductance_uH': l * 1e6,
            'capacitance_pF': c * 1e12,
            'n_stages': n_stages,
            'expected_attenuation_dB': n_stages * 20,
        }

    def synchronize_systems(self, mri_trigger_source: str = "sequence") -> Dict:
        """
        Configure synchronization between PET and MRI.

        Args:
            mri_trigger_source: Source of MRI timing triggers

        Returns:
            Synchronization configuration
        """
        sync_config = {
            'trigger_source': mri_trigger_source,
            'pet_clock_freq_MHz': self.pet_clock_freq / 1e6,
            'mri_clock_source': 'gradient_controller',
        }

        if mri_trigger_source == "sequence":
            # Use MRI sequence timing to gate PET
            sync_config['rf_gating'] = True
            sync_config['rf_gate_advance_us'] = 100  # Gate before RF
            sync_config['rf_gate_hold_us'] = 50  # Hold after RF

        elif mri_trigger_source == "external":
            # Use external synchronization signal
            sync_config['external_clock_MHz'] = 10.0
            sync_config['sync_accuracy_ns'] = 10

        return sync_config

    def apply_rf_deadtime(self, pet_listmode: np.ndarray,
                          rf_timing: np.ndarray,
                          deadtime_us: float = 100) -> np.ndarray:
        """
        Apply deadtime to PET events during MRI RF pulses.

        Args:
            pet_listmode: PET events with timestamps
            rf_timing: RF pulse start/end times
            deadtime_us: Deadtime duration in microseconds

        Returns:
            Filtered PET events
        """
        deadtime_s = deadtime_us * 1e-6
        valid_mask = np.ones(len(pet_listmode), dtype=bool)

        for rf_start, rf_end in rf_timing:
            # Mark events during RF (with margin) as invalid
            mask = (pet_listmode >= rf_start - deadtime_s) & \
                   (pet_listmode <= rf_end + deadtime_s)
            valid_mask &= ~mask

        return pet_listmode[valid_mask]

    def correct_gradient_induced_counts(self, pet_data: np.ndarray,
                                         gradient_timing: np.ndarray,
                                         template: np.ndarray = None) -> np.ndarray:
        """
        Correct for gradient-induced false counts in PET.

        Args:
            pet_data: PET count data (sinogram or list mode)
            gradient_timing: Gradient switching times
            template: Template of gradient-induced artifact

        Returns:
            Corrected PET data
        """
        if template is None:
            # No correction template available
            return pet_data

        # Subtract template scaled by gradient activity
        corrected = pet_data - template

        # Ensure non-negative
        return np.maximum(corrected, 0)

    def assess_image_quality_impact(self) -> Dict:
        """
        Assess interference impact on image quality.

        Returns:
            Quality impact assessment
        """
        assessment = {
            'pet_impact': {},
            'mri_impact': {},
            'mitigation_effectiveness': {},
        }

        # PET quality impact
        assessment['pet_impact'] = {
            'timing_degradation_percent': 5 if self.harmonic_near_larmor else 2,
            'sensitivity_loss_percent': 10,  # Due to shielding
            'energy_resolution_degradation_percent': 3,
        }

        # MRI quality impact
        rf_leakage = self.calculate_pet_rf_leakage(
            self.rf_shielding.total_rf_attenuation_db
        )
        assessment['mri_impact'] = {
            'snr_degradation_percent': 5 if rf_leakage < 60 else 2,
            'artifact_risk': 'low' if rf_leakage > 80 else 'moderate',
            'b0_homogeneity_impact_ppm': 0.5,
        }

        # Mitigation effectiveness
        assessment['mitigation_effectiveness'] = {
            'rf_shielding_adequate': self.rf_shielding.total_rf_attenuation_db > 60,
            'gradient_coupling_controlled': True,
            'synchronization_available': True,
        }

        return assessment

    def get_specifications(self) -> Dict:
        """Get interference mitigation specifications."""
        return {
            'b0_field_T': self.b0,
            'larmor_frequency_MHz': self.larmor_freq / 1e6,
            'rf_shielding_db': self.rf_shielding.total_rf_attenuation_db,
            'harmonic_conflict': self.harmonic_near_larmor,
            'pet_clock_MHz': self.pet_clock_freq / 1e6,
            'filter_design': self.design_rf_filter(
                self.larmor_freq, 1e6, 60
            ),
            'quality_impact': self.assess_image_quality_impact(),
        }
