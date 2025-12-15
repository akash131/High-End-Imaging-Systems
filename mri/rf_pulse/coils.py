"""
RF Coil Design for MRI Systems.

Implements transmit and receive coil models including birdcage,
surface coils, and phased arrays.
"""

import numpy as np
from typing import Tuple, List, Optional, Dict
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from enum import Enum


class CoilMode(Enum):
    """RF coil operating modes."""
    TRANSMIT = "transmit"
    RECEIVE = "receive"
    TRANSCEIVE = "transceive"


class PolarizationMode(Enum):
    """RF field polarization."""
    LINEAR = "linear"
    QUADRATURE = "quadrature"  # Circularly polarized
    PARALLEL_TX = "parallel_tx"  # Multiple independent transmit channels


@dataclass
class CoilElement:
    """Single coil element geometry and properties."""

    # Position and orientation
    position: Tuple[float, float, float]  # Center position (x, y, z) in meters
    normal: Tuple[float, float, float]    # Normal vector
    rotation: float = 0.0                  # Rotation about normal in radians

    # Geometry
    element_type: str = "loop"             # loop, strip, saddle
    size: Tuple[float, ...] = (0.1,)       # Size parameters (radius for loop)

    # Electrical properties
    inductance: float = 1e-6              # H
    resistance: float = 0.5               # Ω
    capacitance: float = 10e-12           # F (tuning capacitor)

    @property
    def resonant_frequency(self) -> float:
        """Calculate resonant frequency in Hz."""
        return 1 / (2 * np.pi * np.sqrt(self.inductance * self.capacitance))

    @property
    def quality_factor(self) -> float:
        """Calculate unloaded Q factor."""
        omega = 2 * np.pi * self.resonant_frequency
        return omega * self.inductance / self.resistance


class RFCoil(ABC):
    """Abstract base class for RF coils."""

    def __init__(self, frequency: float, mode: CoilMode = CoilMode.TRANSCEIVE):
        """
        Initialize RF coil.

        Args:
            frequency: Operating frequency in Hz
            mode: Coil operating mode
        """
        self.frequency = frequency
        self.mode = mode
        self.elements: List[CoilElement] = []

    @abstractmethod
    def b1_field(self, position: np.ndarray) -> Tuple[complex, complex, complex]:
        """
        Calculate B1 field at given position.

        Args:
            position: (x, y, z) position in meters

        Returns:
            Complex B1 field components (Bx, By, Bz)
        """
        pass

    def b1_plus(self, position: np.ndarray) -> complex:
        """
        Calculate B1+ (transmit) field component.

        B1+ = (Bx + i*By) / 2 (rotating frame, right-hand polarized)

        Args:
            position: (x, y, z) position in meters

        Returns:
            Complex B1+ amplitude
        """
        bx, by, bz = self.b1_field(position)
        return (bx + 1j * by) / 2

    def b1_minus(self, position: np.ndarray) -> complex:
        """
        Calculate B1- (receive sensitivity) field component.

        B1- = (Bx - i*By)* / 2 (rotating frame, left-hand polarized)

        Args:
            position: (x, y, z) position in meters

        Returns:
            Complex B1- amplitude
        """
        bx, by, bz = self.b1_field(position)
        return np.conj(bx - 1j * by) / 2

    def calculate_field_map(self, grid_size: int = 32,
                            roi_size: float = 0.4) -> Dict:
        """
        Calculate B1 field map over a volume.

        Args:
            grid_size: Number of grid points per dimension
            roi_size: Size of ROI cube in meters

        Returns:
            Dictionary with field maps
        """
        coords = np.linspace(-roi_size/2, roi_size/2, grid_size)
        X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')

        B1plus = np.zeros((grid_size, grid_size, grid_size), dtype=complex)
        B1minus = np.zeros((grid_size, grid_size, grid_size), dtype=complex)

        for i in range(grid_size):
            for j in range(grid_size):
                for k in range(grid_size):
                    pos = np.array([X[i,j,k], Y[i,j,k], Z[i,j,k]])
                    B1plus[i,j,k] = self.b1_plus(pos)
                    B1minus[i,j,k] = self.b1_minus(pos)

        return {
            'X': X,
            'Y': Y,
            'Z': Z,
            'B1plus': B1plus,
            'B1minus': B1minus,
            'B1plus_mag': np.abs(B1plus),
            'B1minus_mag': np.abs(B1minus),
        }


class BirdcageCoil(RFCoil):
    """
    Birdcage RF coil for volume imaging.

    Standard transmit/receive coil for body and head imaging.
    """

    def __init__(self, frequency: float, radius: float = 0.15,
                 length: float = 0.40, n_rungs: int = 16,
                 polarization: PolarizationMode = PolarizationMode.QUADRATURE,
                 mode: CoilMode = CoilMode.TRANSCEIVE):
        """
        Initialize birdcage coil.

        Args:
            frequency: Operating frequency in Hz
            radius: Coil radius in meters
            length: Coil length in meters
            n_rungs: Number of rungs (typically 8, 16, or 32)
            polarization: Polarization mode
            mode: Operating mode
        """
        super().__init__(frequency, mode)

        self.radius = radius
        self.length = length
        self.n_rungs = n_rungs
        self.polarization = polarization

        # Create coil elements (rungs)
        self._create_rungs()

        # Electrical properties
        self.rung_inductance = 50e-9  # H
        self.end_ring_inductance = 20e-9  # H
        self._calculate_tuning()

    def _create_rungs(self):
        """Create rung elements around circumference."""
        for i in range(self.n_rungs):
            angle = 2 * np.pi * i / self.n_rungs
            x = self.radius * np.cos(angle)
            y = self.radius * np.sin(angle)

            element = CoilElement(
                position=(x, y, 0),
                normal=(np.cos(angle), np.sin(angle), 0),
                element_type="rung",
                size=(self.length,),
            )
            self.elements.append(element)

    def _calculate_tuning(self):
        """Calculate capacitor values for tuning."""
        # Simplified birdcage resonance calculation
        omega = 2 * np.pi * self.frequency
        L_total = self.rung_inductance + 2 * self.end_ring_inductance / self.n_rungs

        # C = 1 / (ω² * L) for mode 1
        self.tuning_capacitance = 1 / (omega**2 * L_total)

    def b1_field(self, position: np.ndarray) -> Tuple[complex, complex, complex]:
        """
        Calculate B1 field at position.

        For ideal birdcage in quadrature mode, field is uniform and
        circularly polarized in the transverse plane.

        Args:
            position: (x, y, z) position in meters

        Returns:
            Complex B1 field components
        """
        x, y, z = position
        r = np.sqrt(x**2 + y**2)

        # Check if inside coil
        if r > self.radius or abs(z) > self.length / 2:
            # Outside coil - field falls off
            falloff = np.exp(-(r - self.radius)**2 / (0.1 * self.radius)**2)
            if abs(z) > self.length / 2:
                falloff *= np.exp(-(abs(z) - self.length/2)**2 / (0.1 * self.length)**2)
        else:
            falloff = 1.0

        # Ideal birdcage produces uniform transverse field
        # Normalize to 1 μT at center with 1 A current
        b1_amplitude = 1e-6 * falloff

        if self.polarization == PolarizationMode.QUADRATURE:
            # Circularly polarized: Bx + i*By
            bx = b1_amplitude
            by = 1j * b1_amplitude
        else:
            # Linearly polarized along x
            bx = b1_amplitude
            by = 0

        bz = 0  # No longitudinal component

        return bx, by, bz

    def efficiency(self) -> float:
        """
        Calculate coil efficiency (μT/√W).

        Returns:
            B1 field per square root of power
        """
        # Typical birdcage efficiency
        # η ∝ √Q / V, where V is coil volume
        volume = np.pi * self.radius**2 * self.length
        q_factor = 200  # Typical unloaded Q

        return 1.0 / np.sqrt(volume) * np.sqrt(q_factor / 200)  # Normalized


class SurfaceCoil(RFCoil):
    """
    Single-loop surface coil for localized imaging.

    Provides high SNR near the coil but limited depth penetration.
    """

    def __init__(self, frequency: float, radius: float = 0.05,
                 position: Tuple[float, float, float] = (0, 0, 0.1),
                 normal: Tuple[float, float, float] = (0, 0, -1),
                 mode: CoilMode = CoilMode.RECEIVE):
        """
        Initialize surface coil.

        Args:
            frequency: Operating frequency in Hz
            radius: Loop radius in meters
            position: Coil center position
            normal: Coil normal vector (points away from imaging region)
            mode: Operating mode (typically receive-only)
        """
        super().__init__(frequency, mode)

        self.coil_radius = radius
        self.coil_position = np.array(position)
        self.coil_normal = np.array(normal) / np.linalg.norm(normal)

        # Create single element
        self.elements.append(CoilElement(
            position=position,
            normal=normal,
            element_type="loop",
            size=(radius,),
        ))

    def b1_field(self, position: np.ndarray) -> Tuple[complex, complex, complex]:
        """
        Calculate B1 field using Biot-Savart for circular loop.

        Args:
            position: (x, y, z) position in meters

        Returns:
            Complex B1 field components
        """
        mu0 = 4 * np.pi * 1e-7

        # Position relative to coil center
        rel_pos = position - self.coil_position

        # Transform to coil coordinate system
        # z-axis along coil normal
        z_axis = self.coil_normal

        # Create orthonormal basis
        if abs(z_axis[2]) < 0.9:
            x_axis = np.cross(z_axis, [0, 0, 1])
        else:
            x_axis = np.cross(z_axis, [1, 0, 0])
        x_axis = x_axis / np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)

        # Local coordinates
        x_local = np.dot(rel_pos, x_axis)
        y_local = np.dot(rel_pos, y_axis)
        z_local = np.dot(rel_pos, z_axis)

        rho = np.sqrt(x_local**2 + y_local**2)
        r = np.sqrt(rho**2 + z_local**2)

        a = self.coil_radius

        if r < 1e-10:
            # At center of loop
            bz_local = mu0 / (2 * a)
            bx_local = 0
            by_local = 0
        else:
            # Off-center: use approximation for axial and radial components
            # Full solution requires elliptic integrals

            # Simplified axial field (along coil axis)
            bz_local = mu0 * a**2 / (2 * (a**2 + z_local**2)**1.5)

            # Radial field component (in coil plane)
            if rho > 1e-10:
                # Near-axis approximation
                br_local = mu0 * a**2 * rho * z_local / (
                    2 * (a**2 + z_local**2)**2.5
                ) * 3/2
            else:
                br_local = 0

            # Convert radial to x,y components
            if rho > 1e-10:
                bx_local = br_local * x_local / rho
                by_local = br_local * y_local / rho
            else:
                bx_local = 0
                by_local = 0

        # Transform back to lab frame
        b_local = np.array([bx_local, by_local, bz_local])
        rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])
        b_lab = rotation_matrix @ b_local

        return complex(b_lab[0]), complex(b_lab[1]), complex(b_lab[2])

    def sensitivity_profile(self, depth: float) -> float:
        """
        Calculate relative sensitivity at given depth from coil.

        Args:
            depth: Distance from coil surface in meters

        Returns:
            Relative sensitivity (normalized to 1 at surface)
        """
        # Sensitivity falls off approximately as 1/(distance)³ for dipole
        # Modified by coil geometry
        a = self.coil_radius

        # On-axis sensitivity
        return (a**2 / (a**2 + depth**2))**1.5


class PhasedArrayCoil(RFCoil):
    """
    Phased array receive coil.

    Multiple surface coil elements for parallel imaging capability.
    """

    def __init__(self, frequency: float, n_elements: int = 8,
                 array_radius: float = 0.15, element_radius: float = 0.05,
                 mode: CoilMode = CoilMode.RECEIVE):
        """
        Initialize phased array coil.

        Args:
            frequency: Operating frequency in Hz
            n_elements: Number of coil elements
            array_radius: Radius of array arrangement
            element_radius: Radius of each element
            mode: Operating mode
        """
        super().__init__(frequency, mode)

        self.n_elements = n_elements
        self.array_radius = array_radius
        self.element_radius = element_radius

        self.coil_elements: List[SurfaceCoil] = []
        self._create_array()

    def _create_array(self):
        """Create array of surface coil elements."""
        for i in range(self.n_elements):
            angle = 2 * np.pi * i / self.n_elements

            # Position on cylinder surface
            x = self.array_radius * np.cos(angle)
            y = self.array_radius * np.sin(angle)
            z = 0

            # Normal points inward
            normal = (-np.cos(angle), -np.sin(angle), 0)

            coil = SurfaceCoil(
                frequency=self.frequency,
                radius=self.element_radius,
                position=(x, y, z),
                normal=normal,
                mode=self.mode,
            )
            self.coil_elements.append(coil)

    def b1_field(self, position: np.ndarray) -> Tuple[complex, complex, complex]:
        """
        Calculate combined B1 field from all elements.

        For receive, this represents the root-sum-of-squares combination.

        Args:
            position: (x, y, z) position in meters

        Returns:
            Complex B1 field components
        """
        bx_total = 0j
        by_total = 0j
        bz_total = 0j

        for coil in self.coil_elements:
            bx, by, bz = coil.b1_field(position)
            bx_total += abs(bx)**2
            by_total += abs(by)**2
            bz_total += abs(bz)**2

        # RSS combination
        return np.sqrt(bx_total), np.sqrt(by_total), np.sqrt(bz_total)

    def element_sensitivities(self, position: np.ndarray) -> List[complex]:
        """
        Get individual element sensitivities at position.

        Used for parallel imaging (SENSE, GRAPPA).

        Args:
            position: (x, y, z) position in meters

        Returns:
            List of complex sensitivities for each element
        """
        sensitivities = []
        for coil in self.coil_elements:
            s = coil.b1_minus(position)
            sensitivities.append(s)
        return sensitivities

    def g_factor_map(self, acceleration: int, grid_size: int = 32,
                     roi_size: float = 0.3) -> np.ndarray:
        """
        Calculate geometry factor (g-factor) map for parallel imaging.

        Args:
            acceleration: Acceleration factor (R)
            grid_size: Grid size for calculation
            roi_size: ROI size in meters

        Returns:
            2D g-factor map (axial slice)
        """
        coords = np.linspace(-roi_size/2, roi_size/2, grid_size)
        X, Y = np.meshgrid(coords, coords, indexing='ij')

        g_map = np.ones((grid_size, grid_size))

        for i in range(grid_size):
            for j in range(grid_size):
                pos = np.array([X[i,j], Y[i,j], 0])

                # Get sensitivity matrix
                sensitivities = self.element_sensitivities(pos)
                S = np.array(sensitivities).reshape(-1, 1)

                # Simplified g-factor calculation
                # g = √[(S^H S)^-1]_ii * √[S^H S]_ii
                SHS = np.conj(S.T) @ S
                if np.abs(SHS) > 1e-10:
                    g_map[i,j] = 1.0 / np.sqrt(np.abs(SHS[0,0]))
                else:
                    g_map[i,j] = float('inf')

        return g_map
