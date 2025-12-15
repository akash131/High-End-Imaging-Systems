"""
X-ray Detector Array Design for CT Scanners.

Implements detector modeling including scintillator response,
photodiode arrays, and data acquisition.
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass, field
from enum import Enum


class DetectorType(Enum):
    """CT detector technologies."""
    SCINTILLATOR_PHOTODIODE = "scintillator_photodiode"  # Indirect conversion
    DIRECT_CONVERSION = "direct_conversion"  # CdTe/CZT
    PHOTON_COUNTING = "photon_counting"  # Energy-resolving


class ScintillatorMaterial(Enum):
    """Scintillator materials for CT detectors."""
    GADOX = "gadox"          # Gd2O2S:Tb (Gadolinium Oxysulfide)
    GOS = "gos"              # Alternative name for GadOx
    CWO = "cwo"              # CdWO4 (Cadmium Tungstate)
    CSI = "csi"              # CsI:Tl (Cesium Iodide)
    LYSO = "lyso"            # Lu2SiO5 (for photon counting)
    GAGG = "gagg"            # Gd3Al2Ga3O12:Ce


@dataclass
class ScintillatorProperties:
    """Physical and optical properties of scintillator material."""

    material: ScintillatorMaterial = ScintillatorMaterial.GADOX

    # Density and composition
    density: float = 7.34           # g/cm³
    effective_Z: float = 59.5       # Effective atomic number

    # Optical properties
    light_yield: float = 50000      # photons/MeV
    emission_wavelength: float = 545  # nm (peak)
    decay_time: float = 3e-6        # s (primary decay)

    # Detection efficiency
    absorption_length_120keV: float = 0.2  # cm

    @classmethod
    def for_material(cls, material: ScintillatorMaterial) -> 'ScintillatorProperties':
        """Get properties for specific scintillator material."""
        properties = {
            ScintillatorMaterial.GADOX: cls(
                material=material,
                density=7.34,
                effective_Z=59.5,
                light_yield=50000,
                emission_wavelength=545,
                decay_time=3e-6,
            ),
            ScintillatorMaterial.CWO: cls(
                material=material,
                density=7.9,
                effective_Z=64.2,
                light_yield=15000,
                emission_wavelength=470,
                decay_time=14e-6,
            ),
            ScintillatorMaterial.CSI: cls(
                material=material,
                density=4.51,
                effective_Z=54,
                light_yield=54000,
                emission_wavelength=550,
                decay_time=1e-6,
            ),
        }
        return properties.get(material, cls())


@dataclass
class DetectorElement:
    """Single detector element properties."""

    # Geometry
    width: float = 1.0              # mm (in-plane)
    height: float = 1.2             # mm (z-direction)
    depth: float = 2.0              # mm (scintillator thickness)
    pitch: float = 1.0              # mm (center-to-center)

    # Performance
    detection_efficiency: float = 0.98  # DQE at 0 frequency
    fill_factor: float = 0.95          # Active area fraction
    crosstalk: float = 0.02            # Inter-element crosstalk

    # Readout
    integration_time: float = 0.3e-3   # s
    dynamic_range: float = 1e6         # Max/min signal ratio


class DetectorArray:
    """
    CT detector array for single or multi-slice acquisition.
    """

    def __init__(self, n_elements: int = 896,
                 n_rows: int = 64,
                 detector_type: DetectorType = DetectorType.SCINTILLATOR_PHOTODIODE,
                 scintillator: ScintillatorMaterial = ScintillatorMaterial.GADOX):
        """
        Initialize detector array.

        Args:
            n_elements: Number of detector elements per row
            n_rows: Number of detector rows (slices)
            detector_type: Detection technology
            scintillator: Scintillator material
        """
        self.n_elements = n_elements
        self.n_rows = n_rows
        self.detector_type = detector_type
        self.scintillator = scintillator

        # Element configuration
        self.element = DetectorElement()
        self.scint_props = ScintillatorProperties.for_material(scintillator)

        # Array geometry
        self.arc_radius = 950.0        # mm (detector arc radius)
        self.fan_angle = np.deg2rad(52)  # Fan beam angle

        # Calibration data
        self._air_calibration: Optional[np.ndarray] = None
        self._gain_map: Optional[np.ndarray] = None
        self._offset_map: Optional[np.ndarray] = None

        # Initialize calibration
        self._initialize_calibration()

    def _initialize_calibration(self):
        """Initialize calibration arrays with defaults."""
        shape = (self.n_rows, self.n_elements)

        # Air calibration (reference with no object)
        self._air_calibration = np.ones(shape) * 10000  # Arbitrary units

        # Gain variations (slight non-uniformity)
        self._gain_map = 1.0 + 0.02 * np.random.randn(*shape)

        # Dark current offset
        self._offset_map = 5 + 2 * np.random.randn(*shape)

    @property
    def coverage_mm(self) -> float:
        """Total z-coverage in mm."""
        return self.n_rows * self.element.height

    @property
    def total_elements(self) -> int:
        """Total number of detector elements."""
        return self.n_elements * self.n_rows

    def element_positions(self) -> np.ndarray:
        """
        Calculate detector element positions on arc.

        Returns:
            Array of shape (n_elements, 2) with (angle, z) for each element
        """
        # Angular positions
        angles = np.linspace(
            -self.fan_angle / 2,
            self.fan_angle / 2,
            self.n_elements
        )

        # Z positions (rows)
        z_positions = np.linspace(
            -self.coverage_mm / 2 + self.element.height / 2,
            self.coverage_mm / 2 - self.element.height / 2,
            self.n_rows
        )

        return angles, z_positions

    def detection_efficiency(self, energy_keV: float) -> float:
        """
        Calculate detection efficiency at given energy.

        Args:
            energy_keV: Photon energy in keV

        Returns:
            Detection efficiency (0-1)
        """
        # Absorption efficiency in scintillator
        # μ(E) = μ_ref * (E_ref / E)^n  (approximate)
        mu_ref = 1 / self.scint_props.absorption_length_120keV  # at 120 keV
        mu = mu_ref * (120 / energy_keV) ** 2.5

        thickness_cm = self.element.depth / 10
        absorption = 1 - np.exp(-mu * thickness_cm)

        # Total efficiency includes fill factor and optical coupling
        return absorption * self.element.fill_factor * self.element.detection_efficiency

    def simulate_detection(self, incident_flux: np.ndarray,
                          energy_keV: float = 70,
                          add_noise: bool = True) -> np.ndarray:
        """
        Simulate detection of X-ray flux.

        Args:
            incident_flux: Incident photon flux (n_rows, n_elements)
            energy_keV: Mean photon energy
            add_noise: Whether to add quantum and electronic noise

        Returns:
            Detected signal array
        """
        # Apply detection efficiency
        efficiency = self.detection_efficiency(energy_keV)
        detected = incident_flux * efficiency

        # Apply gain and offset
        signal = detected * self._gain_map + self._offset_map

        if add_noise:
            # Quantum noise (Poisson)
            quantum_noise = np.sqrt(detected) * np.random.randn(*detected.shape)

            # Electronic noise
            electronic_noise = 5 * np.random.randn(*detected.shape)  # ~5 counts equivalent

            signal = detected + quantum_noise + electronic_noise
            signal = np.maximum(signal, 0)  # No negative counts

        return signal

    def apply_log_transform(self, signal: np.ndarray) -> np.ndarray:
        """
        Apply logarithmic transform for projection data.

        Args:
            signal: Raw detected signal

        Returns:
            Log-transformed projection (line integrals)
        """
        # Normalize by air calibration
        normalized = signal / self._air_calibration

        # Log transform (Beer-Lambert law)
        # Prevent log of zero/negative
        normalized = np.maximum(normalized, 1e-6)
        projection = -np.log(normalized)

        return projection

    def rebinning_fan_to_parallel(self, fan_projections: np.ndarray,
                                   n_parallel: int = None) -> np.ndarray:
        """
        Rebin fan-beam projections to parallel-beam geometry.

        Args:
            fan_projections: Fan-beam projection data (n_views, n_elements)
            n_parallel: Number of parallel rays (default: n_elements)

        Returns:
            Parallel-beam projection data
        """
        if n_parallel is None:
            n_parallel = self.n_elements

        n_views = fan_projections.shape[0]

        # Calculate rebinning indices
        # For fan-to-parallel: (β, γ) -> (θ, t)
        # θ = β + γ, t = D * sin(γ)

        parallel_projections = np.zeros((n_views, n_parallel))

        # Source-to-isocenter distance (typical CT geometry)
        D = 570  # mm

        for view in range(n_views):
            beta = 2 * np.pi * view / n_views  # View angle

            for j in range(n_parallel):
                t = (j - n_parallel / 2) * D / n_parallel  # Parallel ray position
                gamma = np.arcsin(t / D)  # Fan angle

                # Find source angle for this parallel ray
                theta = beta + gamma

                # Interpolate from fan-beam data
                fan_idx = (gamma + self.fan_angle / 2) / self.fan_angle * self.n_elements

                if 0 <= fan_idx < self.n_elements - 1:
                    i_low = int(fan_idx)
                    i_high = i_low + 1
                    weight = fan_idx - i_low

                    parallel_projections[view, j] = (
                        (1 - weight) * fan_projections[view, i_low] +
                        weight * fan_projections[view, i_high]
                    )

        return parallel_projections

    def dqe(self, frequency_lp_mm: float, dose_level: float = 1.0) -> float:
        """
        Calculate Detective Quantum Efficiency.

        DQE = (SNR_out² / SNR_in²)

        Args:
            frequency_lp_mm: Spatial frequency in line pairs/mm
            dose_level: Relative dose level

        Returns:
            DQE value (0-1)
        """
        # Simplified DQE model
        # DQE(0) is typically 0.6-0.8 for good detectors
        dqe_zero = 0.7

        # DQE falls off with frequency due to MTF
        # DQE(f) ≈ DQE(0) * MTF(f)²
        nyquist = 0.5 / self.element.width  # lp/mm
        mtf = np.sinc(frequency_lp_mm / nyquist) ** 2

        return dqe_zero * mtf ** 2

    def mtf(self, frequency_lp_mm: float) -> float:
        """
        Calculate Modulation Transfer Function.

        Args:
            frequency_lp_mm: Spatial frequency in line pairs/mm

        Returns:
            MTF value (0-1)
        """
        # Aperture MTF (sinc function)
        nyquist = 0.5 / self.element.width  # lp/mm
        aperture_mtf = np.abs(np.sinc(frequency_lp_mm * self.element.width))

        # Include focal spot and motion blur
        # Simplified - just aperture for now
        return aperture_mtf

    def get_specifications(self) -> Dict:
        """Get detector array specifications."""
        return {
            'detector_type': self.detector_type.value,
            'scintillator': self.scintillator.value,
            'n_elements_per_row': self.n_elements,
            'n_rows': self.n_rows,
            'total_elements': self.total_elements,
            'element_width_mm': self.element.width,
            'element_height_mm': self.element.height,
            'z_coverage_mm': self.coverage_mm,
            'fan_angle_deg': np.rad2deg(self.fan_angle),
            'arc_radius_mm': self.arc_radius,
            'dqe_zero': self.dqe(0),
            'fill_factor': self.element.fill_factor,
            'dynamic_range': self.element.dynamic_range,
        }


class PhotonCountingDetector(DetectorArray):
    """
    Photon counting detector with energy discrimination.

    Enables spectral CT and improved dose efficiency.
    """

    def __init__(self, n_elements: int = 896, n_rows: int = 64,
                 n_energy_bins: int = 4,
                 energy_thresholds: List[float] = None):
        """
        Initialize photon counting detector.

        Args:
            n_elements: Number of elements per row
            n_rows: Number of detector rows
            n_energy_bins: Number of energy bins
            energy_thresholds: Energy threshold values in keV
        """
        super().__init__(
            n_elements=n_elements,
            n_rows=n_rows,
            detector_type=DetectorType.PHOTON_COUNTING,
            scintillator=ScintillatorMaterial.GAGG,
        )

        self.n_energy_bins = n_energy_bins

        if energy_thresholds is None:
            # Default thresholds for 4-bin detector
            energy_thresholds = [25, 50, 75, 100]
        self.energy_thresholds = energy_thresholds

        # Photon counting specific parameters
        self.max_count_rate = 100e6  # counts/s/mm²
        self.dead_time = 10e-9       # s (10 ns)
        self.energy_resolution = 0.10  # 10% FWHM

    def simulate_spectral_detection(self, spectrum: Tuple[np.ndarray, np.ndarray],
                                     incident_counts: np.ndarray
                                     ) -> Dict[int, np.ndarray]:
        """
        Simulate energy-resolved photon counting.

        Args:
            spectrum: Tuple of (energies, intensity_weights)
            incident_counts: Total incident count map (n_rows, n_elements)

        Returns:
            Dictionary mapping energy bin index to counts array
        """
        energies, weights = spectrum
        weights = weights / np.sum(weights)  # Normalize

        bin_counts = {}

        for bin_idx in range(self.n_energy_bins):
            e_low = self.energy_thresholds[bin_idx] if bin_idx > 0 else 0
            e_high = self.energy_thresholds[bin_idx]

            # Find photons in this energy range
            mask = (energies >= e_low) & (energies < e_high)
            bin_fraction = np.sum(weights[mask])

            # Apply energy blur (finite resolution)
            # Simplified - just use geometric fraction

            bin_counts[bin_idx] = incident_counts * bin_fraction

            # Add Poisson noise
            bin_counts[bin_idx] = np.random.poisson(bin_counts[bin_idx])

        return bin_counts

    def material_decomposition(self, bin_counts: Dict[int, np.ndarray],
                               materials: List[str] = None
                               ) -> Dict[str, np.ndarray]:
        """
        Perform material decomposition from energy-binned data.

        Args:
            bin_counts: Energy-binned counts from simulate_spectral_detection
            materials: Materials to decompose (default: ['water', 'bone'])

        Returns:
            Dictionary mapping material names to density maps
        """
        if materials is None:
            materials = ['water', 'bone']

        # Simplified 2-material decomposition
        # Real implementation would use calibrated basis functions

        decomposed = {}
        for material in materials:
            decomposed[material] = np.zeros_like(bin_counts[0])

        # Basic decomposition using high/low energy ratio
        if len(bin_counts) >= 2:
            low_energy = bin_counts[0]
            high_energy = bin_counts[self.n_energy_bins - 1]

            # Ratio-based decomposition (simplified)
            ratio = np.where(high_energy > 0, low_energy / high_energy, 0)

            # Water has ratio ~1.5, bone has ratio ~3 (approximate)
            decomposed['water'] = np.clip((3 - ratio) / 1.5, 0, 1)
            decomposed['bone'] = np.clip((ratio - 1.5) / 1.5, 0, 1)

        return decomposed
