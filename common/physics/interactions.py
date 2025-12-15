"""
Photon interaction models for X-ray, CT, PET, and SPECT imaging.
"""

import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass
from enum import Enum
from .constants import PhysicsConstants


class InteractionType(Enum):
    """Types of photon interactions with matter."""
    PHOTOELECTRIC = "photoelectric"
    COMPTON = "compton"
    COHERENT = "coherent"  # Rayleigh scattering
    PAIR_PRODUCTION = "pair_production"
    NO_INTERACTION = "none"


@dataclass
class AttenuationCoefficients:
    """
    Mass attenuation coefficients for different materials and energies.

    Values are linear attenuation coefficients in cm⁻¹ at specific energies.
    """

    # Attenuation coefficients at common imaging energies (cm⁻¹)
    # Format: {energy_keV: {'material': coefficient}}
    COEFFICIENTS: Dict[int, Dict[str, float]] = None

    def __post_init__(self):
        if self.COEFFICIENTS is None:
            self.COEFFICIENTS = {
                # 60 keV (typical diagnostic X-ray)
                60: {
                    'water': 0.206,
                    'soft_tissue': 0.214,
                    'fat': 0.185,
                    'bone_cortical': 0.573,
                    'lung': 0.062,
                    'air': 0.0002,
                    'iodine_contrast': 1.94,  # ~10 mg/mL iodine
                },
                # 80 keV
                80: {
                    'water': 0.184,
                    'soft_tissue': 0.190,
                    'fat': 0.169,
                    'bone_cortical': 0.428,
                    'lung': 0.055,
                    'air': 0.00018,
                    'iodine_contrast': 1.21,
                },
                # 120 keV (CT)
                120: {
                    'water': 0.163,
                    'soft_tissue': 0.168,
                    'fat': 0.153,
                    'bone_cortical': 0.315,
                    'lung': 0.049,
                    'air': 0.00016,
                    'iodine_contrast': 0.72,
                },
                # 140 keV (Tc-99m for SPECT)
                140: {
                    'water': 0.155,
                    'soft_tissue': 0.159,
                    'fat': 0.146,
                    'bone_cortical': 0.281,
                    'lung': 0.047,
                    'air': 0.00015,
                },
                # 511 keV (PET)
                511: {
                    'water': 0.096,
                    'soft_tissue': 0.099,
                    'fat': 0.091,
                    'bone_cortical': 0.169,
                    'lung': 0.029,
                    'air': 0.00010,
                },
            }

    def get_coefficient(self, energy_keV: int, material: str) -> float:
        """
        Get attenuation coefficient for given energy and material.

        Uses linear interpolation for intermediate energies.
        """
        if energy_keV in self.COEFFICIENTS:
            return self.COEFFICIENTS[energy_keV].get(material, 0.0)

        # Interpolate
        energies = sorted(self.COEFFICIENTS.keys())
        if energy_keV < energies[0]:
            return self.COEFFICIENTS[energies[0]].get(material, 0.0)
        if energy_keV > energies[-1]:
            return self.COEFFICIENTS[energies[-1]].get(material, 0.0)

        # Find bracketing energies
        for i, e in enumerate(energies[:-1]):
            if e <= energy_keV <= energies[i + 1]:
                mu1 = self.COEFFICIENTS[e].get(material, 0.0)
                mu2 = self.COEFFICIENTS[energies[i + 1]].get(material, 0.0)
                # Log-linear interpolation
                if mu1 > 0 and mu2 > 0:
                    log_mu = np.log(mu1) + (np.log(mu2) - np.log(mu1)) * \
                             (energy_keV - e) / (energies[i + 1] - e)
                    return np.exp(log_mu)
                return mu1 + (mu2 - mu1) * (energy_keV - e) / (energies[i + 1] - e)

        return 0.0


class PhotonInteraction:
    """
    Models photon interactions with matter for medical imaging.
    """

    def __init__(self, energy_keV: float):
        """
        Initialize photon interaction model.

        Args:
            energy_keV: Photon energy in keV
        """
        self.energy = energy_keV
        self.attenuation = AttenuationCoefficients()
        self._rng = np.random.default_rng()

    def sample_interaction_type(self, material: str = 'soft_tissue') -> InteractionType:
        """
        Sample the type of interaction based on cross-sections.

        Args:
            material: Material type

        Returns:
            InteractionType
        """
        # Simplified model - actual implementation would use detailed cross-sections
        # At diagnostic energies, photoelectric and Compton dominate

        # Energy-dependent branching ratios (approximate)
        if self.energy < 30:
            # Low energy: photoelectric dominant
            pe_prob = 0.8
            compton_prob = 0.15
        elif self.energy < 100:
            # Intermediate: mixed
            pe_prob = 0.3
            compton_prob = 0.65
        elif self.energy < 500:
            # Higher energy: Compton dominant
            pe_prob = 0.05
            compton_prob = 0.90
        else:
            # Very high energy: approaching pair production threshold
            pe_prob = 0.02
            compton_prob = 0.93

        coherent_prob = 1 - pe_prob - compton_prob - 0.01  # Small pair production

        r = self._rng.uniform()
        if r < pe_prob:
            return InteractionType.PHOTOELECTRIC
        elif r < pe_prob + compton_prob:
            return InteractionType.COMPTON
        elif r < pe_prob + compton_prob + coherent_prob:
            return InteractionType.COHERENT
        else:
            return InteractionType.PAIR_PRODUCTION

    def sample_path_length(self, material: str) -> float:
        """
        Sample distance to next interaction using Beer-Lambert law.

        Args:
            material: Material type

        Returns:
            Path length in cm
        """
        mu = self.attenuation.get_coefficient(int(self.energy), material)
        if mu <= 0:
            return float('inf')

        # Inverse CDF sampling: x = -ln(u) / μ
        return -np.log(self._rng.uniform()) / mu

    def transmission_fraction(self, thickness_cm: float, material: str) -> float:
        """
        Calculate fraction of photons transmitted through material.

        Args:
            thickness_cm: Material thickness in cm
            material: Material type

        Returns:
            Transmission fraction (0-1)
        """
        mu = self.attenuation.get_coefficient(int(self.energy), material)
        return np.exp(-mu * thickness_cm)


class ComptonScatter:
    """
    Models Compton scattering for scatter correction in imaging.
    """

    def __init__(self, energy_keV: float):
        """
        Initialize Compton scatter model.

        Args:
            energy_keV: Incident photon energy in keV
        """
        self.incident_energy = energy_keV
        self._rng = np.random.default_rng()
        self.m_e_c2 = PhysicsConstants.ELECTRON_REST_ENERGY  # 511 keV

    def scattered_energy(self, scatter_angle: float) -> float:
        """
        Calculate scattered photon energy using Compton formula.

        Args:
            scatter_angle: Scattering angle in radians

        Returns:
            Scattered photon energy in keV
        """
        E0 = self.incident_energy
        cos_theta = np.cos(scatter_angle)

        return E0 / (1 + (E0 / self.m_e_c2) * (1 - cos_theta))

    def electron_energy(self, scatter_angle: float) -> float:
        """
        Calculate recoil electron kinetic energy.

        Args:
            scatter_angle: Scattering angle in radians

        Returns:
            Electron kinetic energy in keV
        """
        return self.incident_energy - self.scattered_energy(scatter_angle)

    def sample_scatter_angle(self) -> float:
        """
        Sample scatter angle from Klein-Nishina distribution.

        Uses rejection sampling with the Klein-Nishina formula.

        Returns:
            Scatter angle in radians
        """
        alpha = self.incident_energy / self.m_e_c2

        # Maximum value of Klein-Nishina cross-section for rejection sampling
        max_kn = self._klein_nishina_unnormalized(0, alpha)

        while True:
            # Sample angle uniformly
            cos_theta = self._rng.uniform(-1, 1)
            theta = np.arccos(cos_theta)

            # Klein-Nishina probability
            kn = self._klein_nishina_unnormalized(theta, alpha)

            # Accept/reject
            if self._rng.uniform() * max_kn < kn:
                return theta

    def _klein_nishina_unnormalized(self, theta: float, alpha: float) -> float:
        """
        Unnormalized Klein-Nishina differential cross-section.

        Args:
            theta: Scattering angle in radians
            alpha: E₀ / m_e c²

        Returns:
            Relative probability (unnormalized)
        """
        cos_theta = np.cos(theta)
        P = 1 / (1 + alpha * (1 - cos_theta))  # Energy ratio E'/E

        # Klein-Nishina formula (ignoring constants)
        return P**2 * (P + 1/P - (1 - cos_theta**2))

    def generate_scatter_event(self) -> Tuple[float, float, float]:
        """
        Generate a complete scatter event.

        Returns:
            Tuple of (scatter_angle, scattered_energy, electron_energy)
        """
        theta = self.sample_scatter_angle()
        E_scattered = self.scattered_energy(theta)
        E_electron = self.electron_energy(theta)

        return theta, E_scattered, E_electron


class XRaySpectrum:
    """
    Models X-ray tube spectra for CT imaging.
    """

    def __init__(self, tube_voltage_kVp: float, filtration_mm_Al: float = 2.5):
        """
        Initialize X-ray spectrum model.

        Args:
            tube_voltage_kVp: Tube voltage in kVp
            filtration_mm_Al: Aluminum filtration thickness in mm
        """
        self.kVp = tube_voltage_kVp
        self.filtration = filtration_mm_Al

        # Generate spectrum
        self._generate_spectrum()

    def _generate_spectrum(self):
        """Generate the X-ray spectrum using Kramers' rule + filtration."""
        # Energy bins (keV)
        self.energies = np.arange(1, self.kVp + 1, 1.0)

        # Bremsstrahlung spectrum (Kramers' approximation)
        # I(E) ∝ Z * (E_max - E) / E
        self.intensity = np.maximum(0, (self.kVp - self.energies) / self.energies)

        # Apply aluminum filtration (approximate attenuation)
        # μ_Al ≈ 0.2 cm⁻¹ at 60 keV, varies with energy
        mu_Al = 0.5 * (60 / self.energies)**2.5  # Simplified energy dependence
        self.intensity *= np.exp(-mu_Al * self.filtration / 10)  # Convert mm to cm

        # Normalize
        self.intensity /= np.sum(self.intensity)

    def sample_energy(self, n_photons: int = 1) -> np.ndarray:
        """
        Sample photon energies from the spectrum.

        Args:
            n_photons: Number of photons to sample

        Returns:
            Array of photon energies in keV
        """
        return np.random.choice(self.energies, size=n_photons, p=self.intensity)

    def mean_energy(self) -> float:
        """Calculate mean energy of the spectrum."""
        return np.sum(self.energies * self.intensity)

    def hvl_mm_Al(self) -> float:
        """
        Calculate half-value layer in mm of aluminum.

        Returns:
            HVL in mm Al
        """
        # Approximate HVL calculation
        target_transmission = 0.5

        for thickness in np.linspace(0, 20, 1000):
            mu_Al = 0.5 * (60 / self.energies)**2.5
            filtered = self.intensity * np.exp(-mu_Al * thickness / 10)
            if np.sum(filtered) / np.sum(self.intensity) <= target_transmission:
                return thickness

        return 20.0  # Maximum checked


class BeamHardening:
    """
    Models beam hardening effects in CT imaging.
    """

    def __init__(self, spectrum: XRaySpectrum):
        """
        Initialize beam hardening model.

        Args:
            spectrum: Input X-ray spectrum
        """
        self.spectrum = spectrum
        self.attenuation = AttenuationCoefficients()

    def effective_attenuation(self, material: str, thickness_cm: float) -> float:
        """
        Calculate effective attenuation coefficient accounting for beam hardening.

        As the beam passes through material, lower energies are preferentially
        absorbed, shifting the spectrum to higher energies ("hardening").

        Args:
            material: Material type
            thickness_cm: Material thickness in cm

        Returns:
            Effective attenuation coefficient in cm⁻¹
        """
        # Transmit spectrum through material
        transmitted_intensity = np.zeros_like(self.spectrum.intensity)

        for i, (E, I) in enumerate(zip(self.spectrum.energies,
                                       self.spectrum.intensity)):
            mu = self.attenuation.get_coefficient(int(E), material)
            transmitted_intensity[i] = I * np.exp(-mu * thickness_cm)

        # Effective attenuation
        I_in = np.sum(self.spectrum.intensity)
        I_out = np.sum(transmitted_intensity)

        if I_out <= 0 or thickness_cm <= 0:
            return float('inf') if thickness_cm > 0 else 0.0

        return -np.log(I_out / I_in) / thickness_cm

    def cupping_artifact_profile(self, diameter_cm: float, material: str = 'water',
                                  n_points: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate the cupping artifact profile for a cylindrical phantom.

        Args:
            diameter_cm: Phantom diameter in cm
            material: Phantom material
            n_points: Number of profile points

        Returns:
            Tuple of (position array, effective μ array)
        """
        radius = diameter_cm / 2
        x = np.linspace(-radius * 0.99, radius * 0.99, n_points)

        effective_mu = np.zeros(n_points)

        for i, xi in enumerate(x):
            # Path length through cylinder at position x
            path_length = 2 * np.sqrt(radius**2 - xi**2)
            effective_mu[i] = self.effective_attenuation(material, path_length)

        return x, effective_mu
