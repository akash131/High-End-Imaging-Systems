"""
Nuclear physics models for PET and SPECT imaging systems.
"""

import numpy as np
from typing import Tuple, List, Optional
from dataclasses import dataclass
from enum import Enum
from .constants import PhysicsConstants


class DecayMode(Enum):
    """Radioactive decay modes relevant to nuclear medicine."""
    BETA_PLUS = "beta_plus"  # Positron emission (PET)
    ELECTRON_CAPTURE = "electron_capture"
    ISOMERIC_TRANSITION = "isomeric_transition"  # Gamma emission (SPECT)
    BETA_MINUS = "beta_minus"


@dataclass
class Radionuclide:
    """Properties of a radioactive nuclide used in medical imaging."""

    name: str
    symbol: str
    half_life: float  # seconds
    decay_mode: DecayMode
    gamma_energies: List[float]  # keV
    gamma_abundances: List[float]  # fraction per decay
    positron_fraction: float = 0.0  # fraction of decays producing positrons
    max_positron_energy: float = 0.0  # keV

    @property
    def decay_constant(self) -> float:
        """Decay constant λ in s⁻¹."""
        return np.log(2) / self.half_life

    def activity(self, initial_activity: float, time: float) -> float:
        """
        Calculate activity at time t.

        Args:
            initial_activity: Initial activity in Bq
            time: Elapsed time in seconds

        Returns:
            Activity in Bq at time t
        """
        return initial_activity * np.exp(-self.decay_constant * time)

    def time_to_activity(self, initial_activity: float,
                         target_activity: float) -> float:
        """Calculate time required to reach target activity."""
        if target_activity >= initial_activity:
            return 0.0
        return -np.log(target_activity / initial_activity) / self.decay_constant


# Common PET radionuclides
F18 = Radionuclide(
    name="Fluorine-18",
    symbol="18F",
    half_life=PhysicsConstants.HALFLIFE_F18,
    decay_mode=DecayMode.BETA_PLUS,
    gamma_energies=[511.0],  # Annihilation photons
    gamma_abundances=[1.94],  # Two 511 keV photons per positron annihilation
    positron_fraction=0.967,
    max_positron_energy=633.5,
)

C11 = Radionuclide(
    name="Carbon-11",
    symbol="11C",
    half_life=PhysicsConstants.HALFLIFE_C11,
    decay_mode=DecayMode.BETA_PLUS,
    gamma_energies=[511.0],
    gamma_abundances=[1.995],
    positron_fraction=0.998,
    max_positron_energy=960.2,
)

Ga68 = Radionuclide(
    name="Gallium-68",
    symbol="68Ga",
    half_life=PhysicsConstants.HALFLIFE_Ga68,
    decay_mode=DecayMode.BETA_PLUS,
    gamma_energies=[511.0, 1077.3],
    gamma_abundances=[1.78, 0.032],
    positron_fraction=0.891,
    max_positron_energy=1899.1,
)

Rb82 = Radionuclide(
    name="Rubidium-82",
    symbol="82Rb",
    half_life=PhysicsConstants.HALFLIFE_Rb82,
    decay_mode=DecayMode.BETA_PLUS,
    gamma_energies=[511.0, 776.5],
    gamma_abundances=[1.91, 0.151],
    positron_fraction=0.954,
    max_positron_energy=3378.0,
)

# Common SPECT radionuclides
Tc99m = Radionuclide(
    name="Technetium-99m",
    symbol="99mTc",
    half_life=PhysicsConstants.HALFLIFE_Tc99m,
    decay_mode=DecayMode.ISOMERIC_TRANSITION,
    gamma_energies=[140.5],
    gamma_abundances=[0.891],
)

I123 = Radionuclide(
    name="Iodine-123",
    symbol="123I",
    half_life=PhysicsConstants.HALFLIFE_I123,
    decay_mode=DecayMode.ELECTRON_CAPTURE,
    gamma_energies=[159.0, 528.0],
    gamma_abundances=[0.833, 0.014],
)

Tl201 = Radionuclide(
    name="Thallium-201",
    symbol="201Tl",
    half_life=PhysicsConstants.HALFLIFE_Tl201,
    decay_mode=DecayMode.ELECTRON_CAPTURE,
    gamma_energies=[68.9, 70.8, 80.3, 167.4],
    gamma_abundances=[0.274, 0.465, 0.205, 0.10],
)


class NuclearDecay:
    """Simulates radioactive decay events for nuclear imaging."""

    def __init__(self, radionuclide: Radionuclide, initial_activity: float):
        """
        Initialize decay simulation.

        Args:
            radionuclide: The radionuclide to simulate
            initial_activity: Initial activity in Bq
        """
        self.nuclide = radionuclide
        self.initial_activity = initial_activity
        self._rng = np.random.default_rng()

    def generate_decay_times(self, duration: float,
                            start_time: float = 0.0) -> np.ndarray:
        """
        Generate random decay event times using inverse transform sampling.

        Args:
            duration: Time window duration in seconds
            start_time: Start time of the window

        Returns:
            Array of decay times
        """
        # Average number of decays in the time window
        lambda_ = self.nuclide.decay_constant
        activity_start = self.nuclide.activity(self.initial_activity, start_time)
        activity_end = self.nuclide.activity(self.initial_activity,
                                             start_time + duration)

        # Total expected decays (integral of activity over time)
        expected_decays = (activity_start - activity_end) / lambda_

        # Generate Poisson-distributed number of events
        n_decays = self._rng.poisson(expected_decays)

        if n_decays == 0:
            return np.array([])

        # Generate decay times using inverse CDF
        u = self._rng.uniform(0, 1, n_decays)
        times = start_time - np.log(1 - u * (1 - np.exp(-lambda_ * duration))) / lambda_

        return np.sort(times)

    def generate_emissions(self, n_decays: int) -> List[dict]:
        """
        Generate radiation emissions for decay events.

        Args:
            n_decays: Number of decay events

        Returns:
            List of emission dictionaries with energy and type
        """
        emissions = []

        for _ in range(n_decays):
            event = {'gammas': [], 'positron': False}

            # Check for positron emission
            if self._rng.uniform() < self.nuclide.positron_fraction:
                event['positron'] = True
                # Positron energy from beta spectrum (simplified)
                max_e = self.nuclide.max_positron_energy
                event['positron_energy'] = self._sample_beta_spectrum(max_e)

            # Generate gamma emissions
            for energy, abundance in zip(self.nuclide.gamma_energies,
                                        self.nuclide.gamma_abundances):
                if self._rng.uniform() < abundance:
                    event['gammas'].append(energy)

            emissions.append(event)

        return emissions

    def _sample_beta_spectrum(self, max_energy: float) -> float:
        """
        Sample positron energy from simplified beta spectrum.

        Uses the Fermi theory approximation for the beta spectrum shape.
        """
        # Simplified sampling - actual implementation would use full Fermi function
        while True:
            e = self._rng.uniform(0, max_energy)
            p = np.sqrt(e**2 + 2 * e * 511)  # momentum (keV/c)
            w = (e + 511) / 511  # total energy in electron mass units

            # Simplified statistical factor (ignoring Fermi function)
            f = p * w * (max_energy - e)**2

            if self._rng.uniform() < f / (max_energy**2 * 511**2):
                return e


class GammaEmission:
    """Models gamma ray emission and propagation."""

    def __init__(self, energy: float, position: Tuple[float, float, float],
                 direction: Optional[Tuple[float, float, float]] = None):
        """
        Initialize a gamma ray emission.

        Args:
            energy: Photon energy in keV
            position: Emission position (x, y, z) in meters
            direction: Unit direction vector (random if None)
        """
        self.energy = energy
        self.position = np.array(position)

        if direction is None:
            self.direction = self._random_direction()
        else:
            self.direction = np.array(direction) / np.linalg.norm(direction)

        self._rng = np.random.default_rng()

    def _random_direction(self) -> np.ndarray:
        """Generate isotropic random direction."""
        rng = np.random.default_rng()
        cos_theta = rng.uniform(-1, 1)
        sin_theta = np.sqrt(1 - cos_theta**2)
        phi = rng.uniform(0, 2 * np.pi)

        return np.array([
            sin_theta * np.cos(phi),
            sin_theta * np.sin(phi),
            cos_theta
        ])

    def propagate(self, distance: float) -> Tuple[float, float, float]:
        """
        Propagate gamma ray by given distance.

        Args:
            distance: Propagation distance in meters

        Returns:
            New position tuple
        """
        self.position = self.position + distance * self.direction
        return tuple(self.position)

    def compton_scatter(self, scatter_angle: float) -> float:
        """
        Apply Compton scattering and return scattered photon energy.

        Args:
            scatter_angle: Scattering angle in radians

        Returns:
            Energy after scattering in keV
        """
        m_e_c2 = PhysicsConstants.ELECTRON_REST_ENERGY  # 511 keV

        # Compton formula
        self.energy = self.energy / (
            1 + (self.energy / m_e_c2) * (1 - np.cos(scatter_angle))
        )

        # Update direction (simplified - assumes scattering in a plane)
        self.direction = self._scatter_direction(scatter_angle)

        return self.energy

    def _scatter_direction(self, theta: float) -> np.ndarray:
        """Calculate new direction after scattering by angle theta."""
        # Create rotation in the plane containing original direction
        phi = np.random.uniform(0, 2 * np.pi)

        # Find perpendicular vectors
        if abs(self.direction[2]) < 0.9:
            perp1 = np.cross(self.direction, [0, 0, 1])
        else:
            perp1 = np.cross(self.direction, [1, 0, 0])
        perp1 = perp1 / np.linalg.norm(perp1)
        perp2 = np.cross(self.direction, perp1)

        # New direction
        new_dir = (np.cos(theta) * self.direction +
                   np.sin(theta) * (np.cos(phi) * perp1 + np.sin(phi) * perp2))

        return new_dir / np.linalg.norm(new_dir)


class PositronAnnihilation:
    """Models positron annihilation for PET imaging."""

    def __init__(self, position: Tuple[float, float, float],
                 positron_energy: float = 0.0):
        """
        Initialize positron annihilation event.

        Args:
            position: Annihilation position (x, y, z) in meters
            positron_energy: Kinetic energy of positron at emission (keV)
        """
        self.position = np.array(position)
        self.positron_energy = positron_energy
        self._rng = np.random.default_rng()

    def calculate_range(self, medium: str = 'water') -> float:
        """
        Estimate positron range before annihilation.

        Args:
            medium: Tissue type for range calculation

        Returns:
            Mean range in meters
        """
        # Empirical range formula for soft tissue (simplified)
        # R_mean ≈ 0.2 * E_max^1.14 / density (mm)
        density = {'water': 1.0, 'lung': 0.3, 'bone': 1.85}.get(medium, 1.0)
        range_mm = 0.2 * (self.positron_energy / 1000)**1.14 / density
        return range_mm / 1000  # Convert to meters

    def generate_annihilation_photons(self,
                                      non_collinearity_fwhm: float = 0.5
                                      ) -> Tuple[GammaEmission, GammaEmission]:
        """
        Generate two 511 keV annihilation photons.

        Args:
            non_collinearity_fwhm: FWHM of non-collinearity angle in degrees
                                  (typically ~0.5° due to residual momentum)

        Returns:
            Tuple of two GammaEmission objects
        """
        # Generate primary direction
        dir1 = self._random_direction()

        # Apply non-collinearity (Gaussian deviation from 180°)
        if non_collinearity_fwhm > 0:
            sigma = np.deg2rad(non_collinearity_fwhm / 2.355)
            deviation = self._rng.normal(0, sigma)
        else:
            deviation = 0

        # Second photon direction (nominally opposite)
        dir2 = -dir1

        # Apply small angular deviation
        if deviation != 0:
            perp = np.cross(dir2, [0, 0, 1] if abs(dir2[2]) < 0.9 else [1, 0, 0])
            perp = perp / np.linalg.norm(perp)
            dir2 = dir2 * np.cos(deviation) + perp * np.sin(deviation)
            dir2 = dir2 / np.linalg.norm(dir2)

        # Calculate annihilation position (offset from emission by positron range)
        range_offset = self.calculate_range()
        ann_direction = self._random_direction()
        ann_position = self.position + range_offset * ann_direction

        photon1 = GammaEmission(511.0, tuple(ann_position), tuple(dir1))
        photon2 = GammaEmission(511.0, tuple(ann_position), tuple(dir2))

        return photon1, photon2

    def _random_direction(self) -> np.ndarray:
        """Generate isotropic random direction."""
        cos_theta = self._rng.uniform(-1, 1)
        sin_theta = np.sqrt(1 - cos_theta**2)
        phi = self._rng.uniform(0, 2 * np.pi)

        return np.array([
            sin_theta * np.cos(phi),
            sin_theta * np.sin(phi),
            cos_theta
        ])
