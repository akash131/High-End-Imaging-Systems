"""
PET-MRI Hybrid System Integration.

Implements fully integrated PET-MRI systems with simultaneous
acquisition capability. Addresses the extreme engineering challenges
of combining these modalities.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum


class PETMRIArchitecture(Enum):
    """PET-MRI system architectures."""
    SEQUENTIAL = "sequential"       # Separate PET and MRI, sequential imaging
    INSERT = "insert"               # PET insert in MRI bore
    FULLY_INTEGRATED = "integrated"  # Integrated PET in MRI gradient coil


class AcquisitionMode(Enum):
    """Acquisition modes for PET-MRI."""
    SIMULTANEOUS = "simultaneous"   # True simultaneous acquisition
    INTERLEAVED = "interleaved"     # Alternating PET and MRI
    PET_ONLY = "pet_only"
    MRI_ONLY = "mri_only"


@dataclass
class PETMRIGeometry:
    """Geometry parameters for PET-MRI system."""

    # MRI bore
    mri_bore_diameter: float = 600.0      # mm
    mri_field_strength: float = 3.0       # Tesla

    # PET ring
    pet_ring_diameter: float = 550.0      # mm (inside MRI bore)
    pet_axial_fov: float = 250.0          # mm
    pet_transaxial_fov: float = 500.0     # mm

    # Clearances
    patient_bore: float = 500.0           # mm (usable patient bore)
    pet_to_gradient_gap: float = 20.0     # mm (shielding space)


@dataclass
class InterferenceMetrics:
    """Quantifies interference between PET and MRI subsystems."""

    # PET effects on MRI
    pet_rf_leakage_db: float = -80.0      # RF leakage from PET (dB)
    pet_eddy_current_compensation: float = 0.95  # Fraction compensated
    b0_homogeneity_degradation_ppm: float = 1.0  # Added inhomogeneity

    # MRI effects on PET
    gradient_induced_counts: float = 0.0   # False counts from gradients
    rf_pulse_deadtime_us: float = 100.0    # Deadtime during RF
    magnetic_field_sipm_gain_shift: float = 0.02  # Gain change in B0


class PETMRISystem:
    """
    Integrated PET-MRI imaging system.

    Manages the complex interplay between PET and MRI subsystems
    for simultaneous multimodal imaging.
    """

    def __init__(self, architecture: PETMRIArchitecture = PETMRIArchitecture.FULLY_INTEGRATED,
                 geometry: PETMRIGeometry = None):
        """
        Initialize PET-MRI system.

        Args:
            architecture: System architecture type
            geometry: Geometric parameters
        """
        self.architecture = architecture
        self.geometry = geometry or PETMRIGeometry()

        # Subsystem states
        self._mri_active = False
        self._pet_active = False
        self._acquisition_mode = AcquisitionMode.SIMULTANEOUS

        # Interference tracking
        self.interference = InterferenceMetrics()

        # Timing synchronization
        self._mri_trigger_received = False
        self._rf_pulse_active = False
        self._gradient_active = False

        # Performance degradation factors
        self._initialize_performance_factors()

    def _initialize_performance_factors(self):
        """Initialize performance factors based on architecture."""
        if self.architecture == PETMRIArchitecture.FULLY_INTEGRATED:
            self.pet_sensitivity_factor = 0.85  # Some loss due to shielding
            self.mri_snr_factor = 0.95  # Slight SNR reduction
            self.timing_resolution_factor = 1.05  # Slightly degraded timing
        elif self.architecture == PETMRIArchitecture.INSERT:
            self.pet_sensitivity_factor = 0.90
            self.mri_snr_factor = 0.90  # More gradient interference
            self.timing_resolution_factor = 1.02
        else:  # Sequential
            self.pet_sensitivity_factor = 1.0
            self.mri_snr_factor = 1.0
            self.timing_resolution_factor = 1.0

    def configure_acquisition(self, mode: AcquisitionMode,
                               mri_sequence: str = "MPRAGE",
                               pet_duration_min: float = 10.0) -> Dict:
        """
        Configure acquisition protocol.

        Args:
            mode: Acquisition mode
            mri_sequence: MRI sequence type
            pet_duration_min: PET acquisition duration

        Returns:
            Protocol configuration dictionary
        """
        self._acquisition_mode = mode

        protocol = {
            'mode': mode.value,
            'mri_sequence': mri_sequence,
            'pet_duration_min': pet_duration_min,
            'simultaneous': mode == AcquisitionMode.SIMULTANEOUS,
        }

        if mode == AcquisitionMode.SIMULTANEOUS:
            # Configure for simultaneous acquisition
            protocol['pet_gating'] = 'continuous'
            protocol['mri_gating'] = 'none'

            # Check sequence compatibility
            protocol['rf_deadtime_needed'] = mri_sequence in ['EPI', 'HASTE']

        elif mode == AcquisitionMode.INTERLEAVED:
            # Alternating acquisition windows
            protocol['mri_window_ms'] = 500
            protocol['pet_window_ms'] = 500

        return protocol

    def start_acquisition(self) -> bool:
        """
        Start PET-MRI acquisition.

        Returns:
            True if acquisition started successfully
        """
        # Pre-acquisition checks
        if not self._check_interference_levels():
            return False

        if self._acquisition_mode == AcquisitionMode.SIMULTANEOUS:
            self._mri_active = True
            self._pet_active = True
        elif self._acquisition_mode == AcquisitionMode.PET_ONLY:
            self._pet_active = True
        elif self._acquisition_mode == AcquisitionMode.MRI_ONLY:
            self._mri_active = True

        return True

    def _check_interference_levels(self) -> bool:
        """Verify interference is within acceptable limits."""
        # Check RF leakage
        if self.interference.pet_rf_leakage_db > -60:
            return False

        # Check eddy current compensation
        if self.interference.pet_eddy_current_compensation < 0.90:
            return False

        return True

    def handle_mri_trigger(self, trigger_type: str, timestamp: float):
        """
        Handle MRI trigger signals for synchronization.

        Args:
            trigger_type: Type of trigger ('rf_start', 'rf_end', 'gradient_start', etc.)
            timestamp: Trigger timestamp
        """
        if trigger_type == 'rf_start':
            self._rf_pulse_active = True
            # May need to gate PET during high-power RF
            if self._needs_rf_deadtime():
                self._apply_pet_deadtime(timestamp)

        elif trigger_type == 'rf_end':
            self._rf_pulse_active = False

        elif trigger_type == 'gradient_start':
            self._gradient_active = True

        elif trigger_type == 'gradient_end':
            self._gradient_active = False

    def _needs_rf_deadtime(self) -> bool:
        """Check if PET needs deadtime during RF."""
        # High-power RF can cause interference
        return self._acquisition_mode == AcquisitionMode.SIMULTANEOUS

    def _apply_pet_deadtime(self, timestamp: float):
        """Apply deadtime to PET acquisition during RF."""
        # In practice, this would gate the PET electronics
        pass

    def calculate_mr_attenuation_map(self, mr_images: Dict[str, np.ndarray]
                                      ) -> np.ndarray:
        """
        Calculate attenuation map from MRI data.

        MR-based AC is challenging because MRI doesn't directly
        measure electron density. Uses segmentation-based approach.

        Args:
            mr_images: Dictionary of MR images by sequence type

        Returns:
            Attenuation map (μ values in cm⁻¹)
        """
        # Use multiple MR contrasts for segmentation
        # Common approach: Dixon (fat/water), UTE (bone), T1w

        if 'dixon_water' in mr_images and 'dixon_fat' in mr_images:
            return self._dixon_based_ac(
                mr_images['dixon_water'],
                mr_images['dixon_fat'],
                mr_images.get('ute')
            )
        elif 't1w' in mr_images:
            return self._t1_segmentation_ac(mr_images['t1w'])
        else:
            # Simple uniform assumption
            return self._uniform_ac(mr_images[list(mr_images.keys())[0]])

    def _dixon_based_ac(self, water: np.ndarray, fat: np.ndarray,
                        ute: np.ndarray = None) -> np.ndarray:
        """
        Dixon-based attenuation correction.

        Args:
            water: Water image from Dixon
            fat: Fat image from Dixon
            ute: Optional UTE image for bone

        Returns:
            Attenuation map
        """
        # Attenuation coefficients at 511 keV (cm⁻¹)
        mu_air = 0.0
        mu_lung = 0.022
        mu_fat = 0.086
        mu_soft_tissue = 0.096
        mu_bone = 0.151

        # Initialize with air
        mu_map = np.ones_like(water) * mu_air

        # Create masks based on signal intensity
        # Normalize images
        water_norm = water / np.max(water)
        fat_norm = fat / np.max(fat)

        # Tissue classification
        # Air: very low signal in both
        air_mask = (water_norm < 0.05) & (fat_norm < 0.05)

        # Fat: high fat signal
        fat_mask = fat_norm > 0.3

        # Soft tissue: high water signal
        soft_tissue_mask = (water_norm > 0.1) & ~fat_mask & ~air_mask

        # Lung: intermediate signal, specific location (simplified)
        lung_mask = (water_norm > 0.02) & (water_norm < 0.15) & ~fat_mask

        # Assign attenuation values
        mu_map[air_mask] = mu_air
        mu_map[lung_mask] = mu_lung
        mu_map[fat_mask] = mu_fat
        mu_map[soft_tissue_mask] = mu_soft_tissue

        # Bone from UTE if available
        if ute is not None:
            ute_norm = ute / np.max(ute)
            bone_mask = (ute_norm > 0.3) & ~soft_tissue_mask & ~fat_mask
            mu_map[bone_mask] = mu_bone

        return mu_map

    def _t1_segmentation_ac(self, t1w: np.ndarray) -> np.ndarray:
        """Simple T1-weighted segmentation for AC."""
        mu_map = np.ones_like(t1w) * 0.096  # Default soft tissue

        t1_norm = t1w / np.max(t1w)

        # Basic segmentation
        mu_map[t1_norm < 0.05] = 0.0  # Air
        mu_map[t1_norm > 0.8] = 0.086  # Fat (bright on T1)

        return mu_map

    def _uniform_ac(self, image: np.ndarray) -> np.ndarray:
        """Uniform attenuation assumption."""
        mu_map = np.ones_like(image) * 0.096

        # Set background to air
        threshold = np.max(image) * 0.1
        mu_map[image < threshold] = 0.0

        return mu_map

    def motion_correction(self, pet_data: np.ndarray,
                          mri_navigator: np.ndarray) -> np.ndarray:
        """
        Apply MRI-derived motion correction to PET.

        One major advantage of simultaneous PET-MRI.

        Args:
            pet_data: PET sinogram or list-mode data
            mri_navigator: MRI navigator echo data

        Returns:
            Motion-corrected PET data
        """
        # Extract motion parameters from MRI navigator
        motion_params = self._extract_motion_from_navigator(mri_navigator)

        # Apply motion correction to PET
        corrected_pet = self._apply_motion_correction(pet_data, motion_params)

        return corrected_pet

    def _extract_motion_from_navigator(self, navigator: np.ndarray) -> np.ndarray:
        """Extract rigid motion parameters from navigator."""
        # Simplified: return identity (no motion)
        # Real implementation would track respiratory/cardiac motion
        return np.zeros((len(navigator), 6))  # tx, ty, tz, rx, ry, rz

    def _apply_motion_correction(self, data: np.ndarray,
                                  params: np.ndarray) -> np.ndarray:
        """Apply motion correction transforms."""
        # Simplified: return uncorrected
        return data

    def get_system_specifications(self) -> Dict:
        """Get complete system specifications."""
        return {
            'architecture': self.architecture.value,
            'mri_field_strength_T': self.geometry.mri_field_strength,
            'mri_bore_mm': self.geometry.mri_bore_diameter,
            'pet_ring_diameter_mm': self.geometry.pet_ring_diameter,
            'pet_axial_fov_mm': self.geometry.pet_axial_fov,
            'patient_bore_mm': self.geometry.patient_bore,
            'simultaneous_capable': self.architecture != PETMRIArchitecture.SEQUENTIAL,
            'pet_sensitivity_factor': self.pet_sensitivity_factor,
            'mri_snr_factor': self.mri_snr_factor,
            'pet_timing_degradation': self.timing_resolution_factor,
            'rf_shielding_db': self.interference.pet_rf_leakage_db,
        }
