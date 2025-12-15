"""
CT Dose Metrics and CTDI Calculations.

Implements standard dose metrics including CTDIvol, DLP,
and effective dose estimation.
"""

import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass
from enum import Enum


class PhantomType(Enum):
    """Standard CTDI phantoms."""
    HEAD = "head"    # 16 cm diameter
    BODY = "body"    # 32 cm diameter


@dataclass
class DoseMetrics:
    """Collection of dose metrics for a CT scan."""

    # CTDI measurements
    ctdi_100_center: float = 0.0     # mGy (center of phantom)
    ctdi_100_periphery: float = 0.0  # mGy (average of peripheral positions)

    # Computed metrics
    ctdi_w: float = 0.0              # Weighted CTDI (mGy)
    ctdi_vol: float = 0.0            # Volume CTDI (mGy)

    # Scan metrics
    dlp: float = 0.0                 # Dose-Length Product (mGy·cm)
    scan_length: float = 0.0         # cm

    # Estimated effective dose
    effective_dose: float = 0.0      # mSv

    phantom: PhantomType = PhantomType.BODY

    @classmethod
    def from_ctdi_100(cls, center: float, periphery: float,
                      pitch: float, scan_length_cm: float,
                      phantom: PhantomType = PhantomType.BODY) -> 'DoseMetrics':
        """
        Create dose metrics from CTDI100 measurements.

        Args:
            center: CTDI100 at center position (mGy)
            periphery: CTDI100 at periphery (average of 4 positions)
            pitch: Helical pitch
            scan_length_cm: Scan length in cm
            phantom: Phantom type used for measurement

        Returns:
            DoseMetrics instance
        """
        # Weighted CTDI
        ctdi_w = (1/3) * center + (2/3) * periphery

        # Volume CTDI (accounts for pitch)
        ctdi_vol = ctdi_w / pitch if pitch > 0 else ctdi_w

        # Dose-Length Product
        dlp = ctdi_vol * scan_length_cm

        # Effective dose conversion factors (mSv per mGy·cm)
        # From ICRP Publication 103
        conversion_factors = {
            PhantomType.HEAD: 0.0021,
            PhantomType.BODY: 0.015,  # Chest/abdomen
        }
        k = conversion_factors.get(phantom, 0.015)
        effective_dose = dlp * k

        return cls(
            ctdi_100_center=center,
            ctdi_100_periphery=periphery,
            ctdi_w=ctdi_w,
            ctdi_vol=ctdi_vol,
            dlp=dlp,
            scan_length=scan_length_cm,
            effective_dose=effective_dose,
            phantom=phantom,
        )


class CTDICalculator:
    """
    CTDI (CT Dose Index) calculator following IEC 60601-2-44.
    """

    def __init__(self):
        """Initialize CTDI calculator."""
        # Standard phantoms
        self.phantom_diameters = {
            PhantomType.HEAD: 160,  # mm
            PhantomType.BODY: 320,  # mm
        }

        # Ion chamber properties
        self.chamber_length = 100  # mm (standard CTDI chamber)
        self.chamber_volume = 3.0  # cm³

        # Reference values for quality assurance
        self.reference_values = {}

    def calculate_ctdi_100(self, dose_profile: np.ndarray,
                           z_positions: np.ndarray) -> float:
        """
        Calculate CTDI100 from dose profile.

        CTDI100 = (1/nT) ∫ D(z) dz over 100mm

        Args:
            dose_profile: Dose values along z-axis (mGy)
            z_positions: Z positions in mm

        Returns:
            CTDI100 in mGy
        """
        # Integration length (100 mm centered)
        z_center = (z_positions[0] + z_positions[-1]) / 2
        mask = np.abs(z_positions - z_center) <= 50

        if not np.any(mask):
            return 0.0

        # Integrate dose profile
        dose_integral = np.trapz(dose_profile[mask], z_positions[mask])

        # Normalize by nominal beam width (assume single slice for now)
        # In practice, nT is the total collimation
        n_t = 10  # mm (example: 10mm beam width)

        return dose_integral / n_t

    def calculate_ctdi_free_in_air(self, kVp: float, mAs: float,
                                    filtration_mm_Al: float = 7.0) -> float:
        """
        Calculate CTDI free-in-air from tube parameters.

        Uses empirical relationship based on tube output.

        Args:
            kVp: Tube voltage
            mAs: Tube current-time product
            filtration_mm_Al: Total filtration in mm Al

        Returns:
            CTDI100,air in mGy
        """
        # Empirical output coefficient (mGy/mAs at 100 kVp, 7mm Al)
        # Typical value ~0.1 mGy/mAs
        output_coefficient = 0.1

        # kVp dependence (~kVp²)
        kvp_factor = (kVp / 100) ** 2

        # Filtration effect (approximate)
        filtration_factor = np.exp(-0.05 * (filtration_mm_Al - 7))

        return output_coefficient * mAs * kvp_factor * filtration_factor

    def calculate_ctdi_phantom(self, ctdi_air: float,
                               phantom: PhantomType) -> Tuple[float, float]:
        """
        Estimate CTDI in phantom from free-in-air measurement.

        Args:
            ctdi_air: CTDI100 free-in-air (mGy)
            phantom: Phantom type

        Returns:
            Tuple of (center_dose, periphery_dose) in mGy
        """
        # Attenuation factors (empirical)
        if phantom == PhantomType.HEAD:
            center_factor = 0.7
            periphery_factor = 0.9
        else:  # BODY
            center_factor = 0.4
            periphery_factor = 0.7

        center = ctdi_air * center_factor
        periphery = ctdi_air * periphery_factor

        return center, periphery

    def calculate_ssde(self, ctdi_vol: float,
                       patient_diameter: float,
                       phantom: PhantomType = PhantomType.BODY) -> float:
        """
        Calculate Size-Specific Dose Estimate (SSDE).

        SSDE accounts for patient size relative to phantom.

        Args:
            ctdi_vol: Volume CTDI in mGy
            patient_diameter: Effective patient diameter in mm
            phantom: Reference phantom type

        Returns:
            SSDE in mGy
        """
        phantom_diameter = self.phantom_diameters[phantom]

        # SSDE conversion factor (from AAPM Report 204)
        # f = exp(a + b * d_eff)
        # Coefficients for 32cm body phantom
        if phantom == PhantomType.BODY:
            a = 3.704369
            b = -0.03671937
        else:  # HEAD
            a = 1.874799
            b = -0.03871313

        # Effective diameter in cm for formula
        d_eff_cm = patient_diameter / 10

        conversion_factor = np.exp(a + b * d_eff_cm)

        return ctdi_vol * conversion_factor

    def estimate_organ_doses(self, dlp: float,
                              scan_region: str) -> Dict[str, float]:
        """
        Estimate organ doses from DLP.

        Uses conversion factors from CT-Expo or similar.

        Args:
            dlp: Dose-length product in mGy·cm
            scan_region: Scan region ('head', 'chest', 'abdomen', 'pelvis')

        Returns:
            Dictionary of organ doses in mGy
        """
        # Simplified organ dose factors (mGy per mGy·cm DLP)
        # These are rough estimates; actual values depend on many factors
        organ_factors = {
            'head': {
                'brain': 0.023,
                'lens': 0.040,
                'thyroid': 0.001,
            },
            'chest': {
                'lung': 0.017,
                'breast': 0.022,
                'thyroid': 0.012,
                'esophagus': 0.015,
                'heart': 0.014,
            },
            'abdomen': {
                'liver': 0.015,
                'stomach': 0.014,
                'colon': 0.013,
                'kidneys': 0.010,
                'spleen': 0.012,
            },
            'pelvis': {
                'bladder': 0.020,
                'gonads': 0.018,
                'rectum': 0.016,
                'prostate': 0.019,
                'uterus': 0.020,
            },
        }

        factors = organ_factors.get(scan_region.lower(), {})
        return {organ: dlp * factor for organ, factor in factors.items()}

    def calculate_reference_level_comparison(self, ctdi_vol: float, dlp: float,
                                              exam_type: str) -> Dict:
        """
        Compare measured values to diagnostic reference levels (DRLs).

        Args:
            ctdi_vol: Measured CTDIvol in mGy
            dlp: Measured DLP in mGy·cm
            exam_type: Type of examination

        Returns:
            Comparison dictionary
        """
        # Reference levels (example values - actual DRLs vary by region)
        drls = {
            'head_routine': {'ctdi_vol': 60, 'dlp': 1000},
            'head_trauma': {'ctdi_vol': 60, 'dlp': 850},
            'chest_routine': {'ctdi_vol': 12, 'dlp': 400},
            'chest_hr': {'ctdi_vol': 15, 'dlp': 300},
            'abdomen_routine': {'ctdi_vol': 15, 'dlp': 700},
            'abdomen_pelvis': {'ctdi_vol': 15, 'dlp': 1000},
            'cardiac_cta': {'ctdi_vol': 60, 'dlp': 1000},
        }

        drl = drls.get(exam_type.lower(), {'ctdi_vol': 20, 'dlp': 600})

        return {
            'exam_type': exam_type,
            'measured_ctdi_vol': ctdi_vol,
            'reference_ctdi_vol': drl['ctdi_vol'],
            'ctdi_vol_ratio': ctdi_vol / drl['ctdi_vol'],
            'ctdi_vol_within_drl': ctdi_vol <= drl['ctdi_vol'],
            'measured_dlp': dlp,
            'reference_dlp': drl['dlp'],
            'dlp_ratio': dlp / drl['dlp'],
            'dlp_within_drl': dlp <= drl['dlp'],
        }
