"""
Electromagnetic field simulation for medical imaging systems.
"""

import numpy as np
from typing import Tuple, Optional, Callable
from dataclasses import dataclass, field
from .constants import PhysicsConstants


@dataclass
class ElectromagneticField:
    """
    Represents an electromagnetic field distribution in 3D space.

    Used for MRI gradient coils, RF coils, and shim coils simulation.
    """

    # Grid dimensions
    nx: int = 64
    ny: int = 64
    nz: int = 64

    # Physical dimensions (meters)
    x_range: Tuple[float, float] = (-0.25, 0.25)
    y_range: Tuple[float, float] = (-0.25, 0.25)
    z_range: Tuple[float, float] = (-0.25, 0.25)

    # Field components
    bx: np.ndarray = field(default=None, repr=False)
    by: np.ndarray = field(default=None, repr=False)
    bz: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        """Initialize field arrays."""
        if self.bx is None:
            self.bx = np.zeros((self.nx, self.ny, self.nz))
        if self.by is None:
            self.by = np.zeros((self.nx, self.ny, self.nz))
        if self.bz is None:
            self.bz = np.zeros((self.nx, self.ny, self.nz))

        # Create coordinate grids
        self.x = np.linspace(self.x_range[0], self.x_range[1], self.nx)
        self.y = np.linspace(self.y_range[0], self.y_range[1], self.ny)
        self.z = np.linspace(self.z_range[0], self.z_range[1], self.nz)
        self.X, self.Y, self.Z = np.meshgrid(self.x, self.y, self.z, indexing='ij')

    @property
    def magnitude(self) -> np.ndarray:
        """Calculate field magnitude at each point."""
        return np.sqrt(self.bx**2 + self.by**2 + self.bz**2)

    def homogeneity_ppm(self, roi_mask: Optional[np.ndarray] = None) -> float:
        """
        Calculate field homogeneity in ppm within a region of interest.

        Args:
            roi_mask: Boolean mask defining the ROI (default: central sphere)

        Returns:
            Homogeneity in parts per million (peak-to-peak / mean)
        """
        if roi_mask is None:
            # Default: spherical ROI at 70% of bore
            r = np.sqrt(self.X**2 + self.Y**2 + self.Z**2)
            roi_mask = r < 0.175  # 17.5 cm radius

        bz_roi = self.bz[roi_mask]
        if len(bz_roi) == 0:
            return float('inf')

        mean_field = np.mean(bz_roi)
        if mean_field == 0:
            return float('inf')

        deviation = (np.max(bz_roi) - np.min(bz_roi)) / mean_field
        return deviation * 1e6  # Convert to ppm

    def add_uniform_field(self, b0: float, direction: str = 'z'):
        """Add a uniform magnetic field component."""
        if direction == 'x':
            self.bx += b0
        elif direction == 'y':
            self.by += b0
        elif direction == 'z':
            self.bz += b0

    def add_gradient_field(self, gradient: float, axis: str = 'z', direction: str = 'z'):
        """
        Add a linear gradient field.

        Args:
            gradient: Gradient strength in T/m
            axis: Axis along which field varies ('x', 'y', or 'z')
            direction: Field component direction ('x', 'y', or 'z')
        """
        if axis == 'x':
            spatial = self.X
        elif axis == 'y':
            spatial = self.Y
        else:
            spatial = self.Z

        gradient_field = gradient * spatial

        if direction == 'x':
            self.bx += gradient_field
        elif direction == 'y':
            self.by += gradient_field
        else:
            self.bz += gradient_field


class MaxwellSolver:
    """
    Finite difference solver for electromagnetic field equations.

    Used for gradient coil and RF coil design optimization.
    """

    def __init__(self, grid_size: Tuple[int, int, int] = (64, 64, 64),
                 physical_size: Tuple[float, float, float] = (0.5, 0.5, 0.5)):
        """
        Initialize the Maxwell solver.

        Args:
            grid_size: Number of grid points (nx, ny, nz)
            physical_size: Physical dimensions in meters (Lx, Ly, Lz)
        """
        self.nx, self.ny, self.nz = grid_size
        self.Lx, self.Ly, self.Lz = physical_size

        self.dx = self.Lx / (self.nx - 1)
        self.dy = self.Ly / (self.ny - 1)
        self.dz = self.Lz / (self.nz - 1)

        # Initialize field arrays
        self.Ex = np.zeros(grid_size)
        self.Ey = np.zeros(grid_size)
        self.Ez = np.zeros(grid_size)
        self.Bx = np.zeros(grid_size)
        self.By = np.zeros(grid_size)
        self.Bz = np.zeros(grid_size)

        # Current density
        self.Jx = np.zeros(grid_size)
        self.Jy = np.zeros(grid_size)
        self.Jz = np.zeros(grid_size)

    def set_current_loop(self, center: Tuple[float, float, float],
                         radius: float, current: float,
                         normal: str = 'z'):
        """
        Define a circular current loop.

        Args:
            center: Loop center position (x, y, z) in meters
            radius: Loop radius in meters
            current: Current in amperes
            normal: Normal direction of the loop ('x', 'y', or 'z')
        """
        x = np.linspace(-self.Lx/2, self.Lx/2, self.nx)
        y = np.linspace(-self.Ly/2, self.Ly/2, self.ny)
        z = np.linspace(-self.Lz/2, self.Lz/2, self.nz)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

        cx, cy, cz = center

        if normal == 'z':
            # Loop in x-y plane
            r = np.sqrt((X - cx)**2 + (Y - cy)**2)
            theta = np.arctan2(Y - cy, X - cx)
            mask = (np.abs(r - radius) < self.dx) & (np.abs(Z - cz) < self.dz)
            self.Jx[mask] -= current * np.sin(theta[mask]) / (self.dx * self.dz)
            self.Jy[mask] += current * np.cos(theta[mask]) / (self.dx * self.dz)

    def biot_savart_field(self) -> ElectromagneticField:
        """
        Calculate magnetic field using Biot-Savart law.

        Returns:
            ElectromagneticField object with computed B field
        """
        mu0 = PhysicsConstants.VACUUM_PERMEABILITY

        x = np.linspace(-self.Lx/2, self.Lx/2, self.nx)
        y = np.linspace(-self.Ly/2, self.Ly/2, self.ny)
        z = np.linspace(-self.Lz/2, self.Lz/2, self.nz)

        # Find current-carrying elements
        j_magnitude = np.sqrt(self.Jx**2 + self.Jy**2 + self.Jz**2)
        source_mask = j_magnitude > 0
        source_indices = np.argwhere(source_mask)

        Bx = np.zeros((self.nx, self.ny, self.nz))
        By = np.zeros((self.nx, self.ny, self.nz))
        Bz = np.zeros((self.nx, self.ny, self.nz))

        dV = self.dx * self.dy * self.dz

        # Compute field contribution from each source element
        for idx in source_indices:
            i, j, k = idx
            xs, ys, zs = x[i], y[j], z[k]
            jx, jy, jz = self.Jx[i, j, k], self.Jy[i, j, k], self.Jz[i, j, k]

            # Vector from source to field point
            X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
            rx = X - xs
            ry = Y - ys
            rz = Z - zs
            r3 = (rx**2 + ry**2 + rz**2 + 1e-10)**1.5

            # Biot-Savart: dB = (μ₀/4π) * (J × r) / |r|³ * dV
            Bx += (mu0 / (4 * np.pi)) * (jy * rz - jz * ry) / r3 * dV
            By += (mu0 / (4 * np.pi)) * (jz * rx - jx * rz) / r3 * dV
            Bz += (mu0 / (4 * np.pi)) * (jx * ry - jy * rx) / r3 * dV

        result = ElectromagneticField(
            nx=self.nx, ny=self.ny, nz=self.nz,
            x_range=(-self.Lx/2, self.Lx/2),
            y_range=(-self.Ly/2, self.Ly/2),
            z_range=(-self.Lz/2, self.Lz/2),
        )
        result.bx = Bx
        result.by = By
        result.bz = Bz

        return result


class CoilGeometry:
    """Defines coil geometries for MRI gradient and RF coils."""

    @staticmethod
    def saddle_coil(radius: float, length: float, arc_angle: float = 120.0,
                    n_turns: int = 1) -> list:
        """
        Generate saddle coil geometry for transverse gradient or RF coils.

        Args:
            radius: Coil radius in meters
            length: Coil length in meters
            arc_angle: Arc angle in degrees
            n_turns: Number of turns

        Returns:
            List of wire segments as (start_point, end_point, current_direction)
        """
        segments = []
        arc_rad = np.deg2rad(arc_angle)

        for turn in range(n_turns):
            offset = turn * 0.002  # 2mm spacing between turns
            r = radius + offset

            # Define arc segments
            n_arc_points = 20
            for sign in [1, -1]:
                z_pos = sign * length / 2

                # Upper arc
                theta_start = np.pi/2 - arc_rad/2
                theta_end = np.pi/2 + arc_rad/2
                thetas = np.linspace(theta_start, theta_end, n_arc_points)

                for i in range(len(thetas) - 1):
                    start = (r * np.cos(thetas[i]), r * np.sin(thetas[i]), z_pos)
                    end = (r * np.cos(thetas[i+1]), r * np.sin(thetas[i+1]), z_pos)
                    segments.append((start, end, sign))

        return segments

    @staticmethod
    def golay_coil(radius: float, length: float, n_arcs: int = 4) -> list:
        """
        Generate Golay coil geometry for transverse gradients.

        Args:
            radius: Coil radius in meters
            length: Coil length in meters
            n_arcs: Number of arc pairs

        Returns:
            List of wire segments
        """
        segments = []

        for arc_idx in range(n_arcs):
            z_offset = (arc_idx - n_arcs/2 + 0.5) * length / n_arcs
            arc_angle = 120 - arc_idx * 10  # Varying arc angles

            arc_segs = CoilGeometry.saddle_coil(radius, 0.1, arc_angle)
            for start, end, direction in arc_segs:
                shifted_start = (start[0], start[1], start[2] + z_offset)
                shifted_end = (end[0], end[1], end[2] + z_offset)
                segments.append((shifted_start, shifted_end, direction))

        return segments

    @staticmethod
    def maxwell_pair(radius: float, separation: float, current: float) -> list:
        """
        Generate Maxwell pair geometry for Z-gradient.

        Two circular coils with opposite currents, separated by sqrt(3) * radius
        for optimal linearity.

        Args:
            radius: Coil radius in meters
            separation: Distance between coils in meters
            current: Current magnitude in amperes

        Returns:
            List of coil specifications
        """
        return [
            {'center': (0, 0, separation/2), 'radius': radius,
             'current': current, 'normal': 'z'},
            {'center': (0, 0, -separation/2), 'radius': radius,
             'current': -current, 'normal': 'z'},
        ]
