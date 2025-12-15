"""
Superconducting Magnet Design for MRI Systems.

Implements design calculations for superconducting solenoid magnets
including field homogeneity optimization, stress analysis, and
critical current density considerations.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field
from enum import Enum


class SuperconductorType(Enum):
    """Types of superconducting wire materials."""
    NBTI = "NbTi"           # Niobium-Titanium (most common for MRI)
    NB3SN = "Nb3Sn"         # Niobium-Tin (higher field)
    MGBSN = "MgB2"          # Magnesium Diboride
    YBCO = "YBCO"           # High-temperature superconductor
    REBCO = "REBCO"         # Rare-earth barium copper oxide


@dataclass
class SuperconductorProperties:
    """Material properties of superconducting wire."""

    material: SuperconductorType = SuperconductorType.NBTI

    # Critical temperature (K) at zero field
    tc0: float = 9.8

    # Upper critical field (T) at zero temperature
    bc20: float = 14.5

    # Critical current density parameters (A/mm²)
    jc0: float = 3000.0  # At 4.2K, low field

    # Wire dimensions
    wire_diameter: float = 0.85  # mm
    filament_diameter: float = 0.040  # mm
    cu_ratio: float = 1.3  # Cu:SC ratio

    # Mechanical properties
    yield_strength: float = 600.0  # MPa
    elastic_modulus: float = 130.0  # GPa

    def critical_current_density(self, temperature: float, field: float) -> float:
        """
        Calculate critical current density at given T and B.

        Uses simplified scaling law for NbTi:
        Jc(B,T) = Jc0 * (1 - T/Tc)^n * (Bc2 - B)^m / Bc2^m

        Args:
            temperature: Operating temperature in Kelvin
            field: Magnetic field in Tesla

        Returns:
            Critical current density in A/mm²
        """
        if temperature >= self.tc0:
            return 0.0

        # Temperature-dependent upper critical field
        bc2_t = self.bc20 * (1 - (temperature / self.tc0) ** 2)

        if field >= bc2_t:
            return 0.0

        # Scaling exponents (typical for NbTi)
        n = 1.7
        m = 0.5

        jc = self.jc0 * (1 - temperature / self.tc0) ** n
        jc *= ((bc2_t - field) / bc2_t) ** m

        return jc

    def operating_margin(self, temperature: float, field: float,
                        operating_current: float) -> float:
        """
        Calculate operating margin relative to critical current.

        Args:
            temperature: Operating temperature in K
            field: Local magnetic field in T
            operating_current: Operating current in A

        Returns:
            Margin ratio (Ic/Iop - should be > 1)
        """
        jc = self.critical_current_density(temperature, field)
        wire_area = np.pi * (self.wire_diameter / 2) ** 2
        sc_area = wire_area / (1 + self.cu_ratio)

        ic = jc * sc_area
        return ic / operating_current if operating_current > 0 else float('inf')


@dataclass
class MagnetCoilSection:
    """
    A single solenoid coil section of the magnet.

    MRI magnets typically use multiple concentric coil sections
    with varying dimensions to achieve field homogeneity.
    """

    # Geometry
    inner_radius: float      # m
    outer_radius: float      # m
    z_start: float          # m (axial position of start)
    z_end: float            # m (axial position of end)

    # Winding
    turns_radial: int = 10   # Number of turns in radial direction
    turns_axial: int = 100   # Number of turns in axial direction
    wire_props: SuperconductorProperties = field(default_factory=SuperconductorProperties)

    # Operating parameters
    current: float = 200.0   # Operating current in A

    @property
    def total_turns(self) -> int:
        """Total number of turns in the coil section."""
        return self.turns_radial * self.turns_axial

    @property
    def length(self) -> float:
        """Axial length of the coil."""
        return self.z_end - self.z_start

    @property
    def mean_radius(self) -> float:
        """Mean radius of the coil."""
        return (self.inner_radius + self.outer_radius) / 2

    @property
    def wire_length(self) -> float:
        """Total wire length in meters."""
        return 2 * np.pi * self.mean_radius * self.total_turns

    @property
    def inductance(self) -> float:
        """
        Estimate coil inductance using Wheeler's formula.

        L = μ₀ * N² * A / l  (for long solenoid)

        Returns:
            Inductance in Henries
        """
        mu0 = 4 * np.pi * 1e-7
        area = np.pi * self.mean_radius ** 2
        return mu0 * self.total_turns ** 2 * area / self.length

    @property
    def stored_energy(self) -> float:
        """
        Stored magnetic energy E = 0.5 * L * I².

        Returns:
            Energy in Joules
        """
        return 0.5 * self.inductance * self.current ** 2

    def central_field_contribution(self) -> float:
        """
        Calculate contribution to central B0 field.

        Uses thick solenoid formula for finite-length coil.

        Returns:
            Field contribution at isocenter in Tesla
        """
        mu0 = 4 * np.pi * 1e-7

        # Current density
        j = self.current * self.total_turns / (
            (self.outer_radius - self.inner_radius) * self.length
        )

        # Thick solenoid formula (simplified)
        alpha = self.outer_radius / self.inner_radius
        beta = self.length / (2 * self.inner_radius)

        # Field factor
        f = beta * (
            np.log(alpha + np.sqrt(alpha**2 + beta**2)) -
            np.log(1 + np.sqrt(1 + beta**2))
        )

        return mu0 * j * self.inner_radius * f

    def field_at_point(self, r: float, z: float) -> Tuple[float, float]:
        """
        Calculate field components at a point using elliptic integrals.

        Args:
            r: Radial position in meters
            z: Axial position in meters

        Returns:
            Tuple of (Br, Bz) in Tesla
        """
        mu0 = 4 * np.pi * 1e-7

        # Use superposition of current loops
        n_loops = 20  # Discretization for numerical calculation
        bz_total = 0.0
        br_total = 0.0

        # Current per unit area
        j = self.current * self.total_turns / (
            (self.outer_radius - self.inner_radius) * self.length
        )

        # Integrate over coil cross-section
        for i_r in range(n_loops):
            r_loop = self.inner_radius + (i_r + 0.5) * (
                self.outer_radius - self.inner_radius
            ) / n_loops
            dr = (self.outer_radius - self.inner_radius) / n_loops

            for i_z in range(n_loops):
                z_loop = self.z_start + (i_z + 0.5) * self.length / n_loops
                dz = self.length / n_loops

                # Current in element
                di = j * dr * dz

                # Field from current loop (simplified on-axis formula)
                z_rel = z - z_loop
                denom = (r_loop**2 + z_rel**2)**1.5

                if denom > 0:
                    bz_total += mu0 * di * r_loop**2 / (2 * denom)

        return br_total, bz_total


class SuperconductingMagnet:
    """
    Complete superconducting MRI magnet system.

    Manages multiple coil sections to achieve target field strength
    and homogeneity specifications.
    """

    def __init__(self, field_strength: float = 3.0,
                 bore_diameter: float = 0.7,
                 homogeneity_target_ppm: float = 1.0):
        """
        Initialize MRI magnet system.

        Args:
            field_strength: Target B0 field in Tesla
            bore_diameter: Patient bore diameter in meters
            homogeneity_target_ppm: Target homogeneity in ppm over DSV
        """
        self.field_strength = field_strength
        self.bore_diameter = bore_diameter
        self.homogeneity_target = homogeneity_target_ppm

        self.coil_sections: List[MagnetCoilSection] = []
        self._operating_current = 0.0
        self._is_persistent = False

        # Initialize default coil configuration
        self._design_coils()

    def _design_coils(self):
        """Design coil sections for target field and homogeneity."""
        # Simplified design: concentric solenoids

        # Main coil
        main_coil = MagnetCoilSection(
            inner_radius=self.bore_diameter / 2 + 0.05,  # 5cm clearance
            outer_radius=self.bore_diameter / 2 + 0.15,
            z_start=-0.8,
            z_end=0.8,
            turns_radial=15,
            turns_axial=200,
        )
        self.coil_sections.append(main_coil)

        # Compensation coils at ends for homogeneity
        for z_sign in [-1, 1]:
            comp_coil = MagnetCoilSection(
                inner_radius=self.bore_diameter / 2 + 0.05,
                outer_radius=self.bore_diameter / 2 + 0.12,
                z_start=z_sign * 0.6,
                z_end=z_sign * 0.75,
                turns_radial=8,
                turns_axial=50,
            )
            self.coil_sections.append(comp_coil)

    @property
    def total_inductance(self) -> float:
        """Total magnet inductance (simplified, neglects mutual inductance)."""
        return sum(coil.inductance for coil in self.coil_sections)

    @property
    def total_stored_energy(self) -> float:
        """Total stored magnetic energy in Joules."""
        return 0.5 * self.total_inductance * self._operating_current ** 2

    @property
    def total_wire_length(self) -> float:
        """Total superconducting wire length in meters."""
        return sum(coil.wire_length for coil in self.coil_sections)

    def calculate_field_map(self, grid_size: int = 50,
                            roi_radius: float = 0.25) -> Dict:
        """
        Calculate 3D field map within the imaging volume.

        Args:
            grid_size: Number of grid points per dimension
            roi_radius: Radius of ROI in meters

        Returns:
            Dictionary with field arrays and homogeneity metrics
        """
        # Create coordinate grid
        coords = np.linspace(-roi_radius, roi_radius, grid_size)
        R, Z = np.meshgrid(coords, coords)

        # Calculate Bz at each point
        Bz = np.zeros_like(R)

        for i in range(grid_size):
            for j in range(grid_size):
                r = R[i, j]
                z = Z[i, j]

                # Only calculate for points inside spherical ROI
                if np.sqrt(r**2 + z**2) <= roi_radius:
                    bz_total = 0
                    for coil in self.coil_sections:
                        _, bz = coil.field_at_point(abs(r), z)
                        bz_total += bz
                    Bz[i, j] = bz_total

        # Calculate homogeneity
        mask = np.sqrt(R**2 + Z**2) <= roi_radius
        bz_roi = Bz[mask]

        if len(bz_roi) > 0:
            mean_field = np.mean(bz_roi)
            homogeneity_ppm = (np.max(bz_roi) - np.min(bz_roi)) / mean_field * 1e6
        else:
            mean_field = 0
            homogeneity_ppm = float('inf')

        return {
            'R': R,
            'Z': Z,
            'Bz': Bz,
            'mean_field': mean_field,
            'homogeneity_ppm': homogeneity_ppm,
            'mask': mask,
        }

    def optimize_homogeneity(self, max_iterations: int = 100) -> float:
        """
        Optimize coil geometry for field homogeneity.

        Uses gradient descent to adjust compensation coil parameters.

        Args:
            max_iterations: Maximum optimization iterations

        Returns:
            Final homogeneity in ppm
        """
        best_homogeneity = float('inf')

        for iteration in range(max_iterations):
            # Calculate current field map
            field_map = self.calculate_field_map()
            current_homogeneity = field_map['homogeneity_ppm']

            if current_homogeneity < best_homogeneity:
                best_homogeneity = current_homogeneity

            if current_homogeneity <= self.homogeneity_target:
                break

            # Adjust compensation coils (simplified optimization)
            for coil in self.coil_sections[1:]:  # Skip main coil
                # Perturb coil position slightly
                delta = 0.001 * (1 - iteration / max_iterations)
                coil.z_start += delta * np.sign(coil.z_start)
                coil.z_end += delta * np.sign(coil.z_end)

        return best_homogeneity

    def set_current(self, current: float):
        """Set the operating current for all coils."""
        self._operating_current = current
        for coil in self.coil_sections:
            coil.current = current

    def ramp_to_field(self, target_field: float, ramp_rate: float = 0.01) -> float:
        """
        Calculate current needed for target field and ramp time.

        Args:
            target_field: Target B0 field in Tesla
            ramp_rate: Field ramp rate in T/minute

        Returns:
            Ramp time in minutes
        """
        # Estimate current for target field (simplified linear relationship)
        current_per_tesla = 100.0  # A/T (typical)
        target_current = target_field * current_per_tesla

        ramp_time = abs(target_field - self.field_strength) / ramp_rate
        self.set_current(target_current)
        self.field_strength = target_field

        return ramp_time

    def check_operating_margins(self, temperature: float = 4.2) -> Dict:
        """
        Check superconductor operating margins for all coils.

        Args:
            temperature: Operating temperature in Kelvin

        Returns:
            Dictionary with margin information for each coil
        """
        margins = {}

        for i, coil in enumerate(self.coil_sections):
            # Estimate local field at conductor
            local_field = self.field_strength * 1.2  # Peak field typically higher

            margin = coil.wire_props.operating_margin(
                temperature, local_field, coil.current
            )

            margins[f'coil_{i}'] = {
                'margin': margin,
                'safe': margin > 0.7,  # 30% margin recommended
                'local_field': local_field,
                'current': coil.current,
            }

        return margins

    def get_specifications(self) -> Dict:
        """Get complete magnet specifications."""
        field_map = self.calculate_field_map()

        return {
            'field_strength_T': self.field_strength,
            'bore_diameter_m': self.bore_diameter,
            'total_inductance_H': self.total_inductance,
            'stored_energy_MJ': self.total_stored_energy / 1e6,
            'wire_length_km': self.total_wire_length / 1000,
            'num_coil_sections': len(self.coil_sections),
            'homogeneity_ppm': field_map['homogeneity_ppm'],
            'operating_current_A': self._operating_current,
        }
