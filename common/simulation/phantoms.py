"""
Digital phantoms for imaging system simulation and testing.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class EllipsoidParams:
    """Parameters defining an ellipsoid for phantom generation."""

    center: Tuple[float, float, float]  # (x, y, z) normalized to [-1, 1]
    axes: Tuple[float, float, float]    # Semi-axes (a, b, c)
    angle: float                         # Rotation angle in degrees (about z-axis)
    value: float                         # Intensity/attenuation value


class DigitalPhantom:
    """
    Base class for digital phantoms used in imaging simulation.
    """

    def __init__(self, matrix_size: Tuple[int, int, int] = (256, 256, 256),
                 voxel_size: Tuple[float, float, float] = (1.0, 1.0, 1.0)):
        """
        Initialize digital phantom.

        Args:
            matrix_size: Number of voxels (nx, ny, nz)
            voxel_size: Voxel dimensions in mm
        """
        self.matrix_size = matrix_size
        self.voxel_size = voxel_size
        self._volume = np.zeros(matrix_size, dtype=np.float32)

        # Coordinate grids (normalized to [-1, 1])
        nx, ny, nz = matrix_size
        x = np.linspace(-1, 1, nx)
        y = np.linspace(-1, 1, ny)
        z = np.linspace(-1, 1, nz)
        self.X, self.Y, self.Z = np.meshgrid(x, y, z, indexing='ij')

    @property
    def volume(self) -> np.ndarray:
        """Get the phantom volume."""
        return self._volume

    def add_ellipsoid(self, params: EllipsoidParams):
        """
        Add an ellipsoid to the phantom.

        Args:
            params: Ellipsoid parameters
        """
        cx, cy, cz = params.center
        a, b, c = params.axes
        theta = np.deg2rad(params.angle)

        # Rotate coordinates
        X_rot = (self.X - cx) * np.cos(theta) + (self.Y - cy) * np.sin(theta)
        Y_rot = -(self.X - cx) * np.sin(theta) + (self.Y - cy) * np.cos(theta)
        Z_shift = self.Z - cz

        # Ellipsoid equation
        inside = (X_rot / a)**2 + (Y_rot / b)**2 + (Z_shift / c)**2 <= 1

        self._volume[inside] += params.value

    def add_cylinder(self, center: Tuple[float, float],
                     radius: float, z_range: Tuple[float, float],
                     value: float, axis: str = 'z'):
        """
        Add a cylinder to the phantom.

        Args:
            center: Center position (perpendicular to axis)
            radius: Cylinder radius (normalized)
            z_range: Extent along cylinder axis
            value: Intensity value
            axis: Cylinder axis ('x', 'y', or 'z')
        """
        if axis == 'z':
            r_sq = (self.X - center[0])**2 + (self.Y - center[1])**2
            inside = (r_sq <= radius**2) & (self.Z >= z_range[0]) & (self.Z <= z_range[1])
        elif axis == 'y':
            r_sq = (self.X - center[0])**2 + (self.Z - center[1])**2
            inside = (r_sq <= radius**2) & (self.Y >= z_range[0]) & (self.Y <= z_range[1])
        else:  # axis == 'x'
            r_sq = (self.Y - center[0])**2 + (self.Z - center[1])**2
            inside = (r_sq <= radius**2) & (self.X >= z_range[0]) & (self.X <= z_range[1])

        self._volume[inside] += value

    def add_sphere(self, center: Tuple[float, float, float],
                   radius: float, value: float):
        """
        Add a sphere to the phantom.

        Args:
            center: Sphere center (x, y, z)
            radius: Sphere radius (normalized)
            value: Intensity value
        """
        cx, cy, cz = center
        r_sq = (self.X - cx)**2 + (self.Y - cy)**2 + (self.Z - cz)**2
        inside = r_sq <= radius**2
        self._volume[inside] += value

    def get_slice(self, axis: str = 'z', index: Optional[int] = None) -> np.ndarray:
        """
        Extract a 2D slice from the phantom.

        Args:
            axis: Slice axis ('x', 'y', or 'z')
            index: Slice index (middle if None)

        Returns:
            2D slice array
        """
        if index is None:
            index = self.matrix_size[{'x': 0, 'y': 1, 'z': 2}[axis]] // 2

        if axis == 'z':
            return self._volume[:, :, index]
        elif axis == 'y':
            return self._volume[:, index, :]
        else:
            return self._volume[index, :, :]

    def project(self, angle: float, axis: str = 'z') -> np.ndarray:
        """
        Create a projection of the phantom at given angle.

        Args:
            angle: Projection angle in degrees
            axis: Rotation axis

        Returns:
            2D projection array
        """
        # Simple parallel-beam projection (sum along rotated direction)
        theta = np.deg2rad(angle)

        if axis == 'z':
            # Rotate in x-y plane
            return np.sum(self._volume, axis=0)  # Simplified - actual rotation needed

        return np.sum(self._volume, axis=0)


class SheppLoganPhantom(DigitalPhantom):
    """
    Shepp-Logan head phantom for CT simulation.

    This phantom is the standard test phantom for CT reconstruction algorithms.
    """

    # Standard Shepp-Logan ellipsoid parameters
    STANDARD_ELLIPSOIDS = [
        # (center_x, center_y, center_z, a, b, c, angle, value)
        (0.0, 0.0, 0.0, 0.69, 0.92, 0.81, 0, 1.0),         # Skull (outer)
        (0.0, -0.0184, 0.0, 0.6624, 0.874, 0.78, 0, -0.98), # Brain (inner skull)
        (0.22, 0.0, 0.0, 0.11, 0.31, 0.22, -18, -0.02),     # Right ventricle
        (-0.22, 0.0, 0.0, 0.16, 0.41, 0.28, 18, -0.02),     # Left ventricle
        (0.0, 0.35, 0.0, 0.21, 0.25, 0.41, 0, 0.01),        # Top lesion
        (0.0, 0.1, 0.0, 0.046, 0.046, 0.05, 0, 0.01),       # Center lesion
        (0.0, -0.1, 0.0, 0.046, 0.046, 0.05, 0, 0.01),      # Lower center
        (-0.08, -0.605, 0.0, 0.046, 0.023, 0.05, 0, 0.01),  # Left small
        (0.0, -0.606, 0.0, 0.023, 0.023, 0.02, 0, 0.01),    # Center small
        (0.06, -0.605, 0.0, 0.023, 0.046, 0.02, 0, 0.01),   # Right small
    ]

    def __init__(self, matrix_size: Tuple[int, int, int] = (256, 256, 256),
                 modified: bool = True):
        """
        Initialize Shepp-Logan phantom.

        Args:
            matrix_size: Number of voxels
            modified: Use modified (higher contrast) version
        """
        super().__init__(matrix_size)

        # Contrast modification factor
        contrast_factor = 1.0 if not modified else 10.0

        # Add all ellipsoids
        for params in self.STANDARD_ELLIPSOIDS:
            cx, cy, cz, a, b, c, angle, value = params
            ellipsoid = EllipsoidParams(
                center=(cx, cy, cz),
                axes=(a, b, c),
                angle=angle,
                value=value * contrast_factor
            )
            self.add_ellipsoid(ellipsoid)


class ACRPhantom(DigitalPhantom):
    """
    ACR (American College of Radiology) MRI phantom simulation.

    Contains structures for testing spatial resolution, contrast,
    and geometric accuracy.
    """

    def __init__(self, matrix_size: Tuple[int, int, int] = (256, 256, 128)):
        """Initialize ACR phantom."""
        super().__init__(matrix_size)
        self._build_phantom()

    def _build_phantom(self):
        """Construct the ACR phantom structure."""
        # Outer cylinder (water-filled)
        self.add_cylinder(
            center=(0.0, 0.0),
            radius=0.85,
            z_range=(-0.9, 0.9),
            value=1.0
        )

        # Resolution insert (array of small rods)
        for i in range(5):
            for j in range(5):
                x = -0.4 + i * 0.2
                y = -0.4 + j * 0.2
                radius = 0.02 * (5 - i)  # Varying sizes
                if radius > 0:
                    self.add_cylinder(
                        center=(x, y),
                        radius=radius,
                        z_range=(0.3, 0.5),
                        value=-0.5
                    )

        # Contrast spheres at different concentrations
        concentrations = [0.0, 0.2, 0.4, 0.6, 0.8]
        for i, conc in enumerate(concentrations):
            angle = i * 2 * np.pi / 5
            x = 0.5 * np.cos(angle)
            y = 0.5 * np.sin(angle)
            self.add_sphere(
                center=(x, y, -0.5),
                radius=0.08,
                value=conc - 1.0
            )


class DERENZOPhantom(DigitalPhantom):
    """
    Derenzo phantom for PET/SPECT resolution testing.

    Contains sectors of hot rods with varying diameters.
    """

    def __init__(self, matrix_size: Tuple[int, int, int] = (256, 256, 64),
                 rod_diameters_mm: List[float] = None):
        """
        Initialize Derenzo phantom.

        Args:
            matrix_size: Phantom matrix size
            rod_diameters_mm: List of rod diameters for each sector
        """
        super().__init__(matrix_size)

        if rod_diameters_mm is None:
            rod_diameters_mm = [4.8, 4.0, 3.2, 2.4, 1.6, 1.2]

        self._build_phantom(rod_diameters_mm)

    def _build_phantom(self, rod_diameters: List[float]):
        """Construct the Derenzo phantom."""
        # Background cylinder
        self.add_cylinder(
            center=(0.0, 0.0),
            radius=0.9,
            z_range=(-0.9, 0.9),
            value=0.1  # Low background activity
        )

        n_sectors = len(rod_diameters)
        sector_angle = 2 * np.pi / n_sectors

        # Physical size for normalization (assuming 200mm diameter)
        phantom_radius_mm = 100.0

        for sector, diameter in enumerate(rod_diameters):
            # Sector center angle
            theta_center = sector * sector_angle + sector_angle / 2

            # Rod spacing = 2 * diameter (center to center)
            spacing = 2 * diameter / phantom_radius_mm

            # Generate triangular rod pattern within sector
            self._add_sector_rods(
                theta_start=sector * sector_angle,
                theta_end=(sector + 1) * sector_angle,
                rod_radius=diameter / (2 * phantom_radius_mm),
                spacing=spacing
            )

    def _add_sector_rods(self, theta_start: float, theta_end: float,
                         rod_radius: float, spacing: float):
        """Add rods in a triangular pattern within a sector."""
        # Generate rod positions in triangular lattice
        n_rods_radial = int(0.6 / spacing)

        for i in range(n_rods_radial):
            r = 0.15 + i * spacing * np.sqrt(3) / 2

            # Number of rods at this radius
            arc_length = r * (theta_end - theta_start)
            n_rods_arc = max(1, int(arc_length / spacing))

            for j in range(n_rods_arc):
                theta = theta_start + (j + 0.5 + 0.5 * (i % 2)) * (theta_end - theta_start) / n_rods_arc

                if theta < theta_end:
                    x = r * np.cos(theta)
                    y = r * np.sin(theta)

                    self.add_cylinder(
                        center=(x, y),
                        radius=rod_radius,
                        z_range=(-0.8, 0.8),
                        value=1.0  # Hot rod activity
                    )


class CardiacPhantom(DigitalPhantom):
    """
    Simplified cardiac phantom for nuclear cardiology simulation.
    """

    def __init__(self, matrix_size: Tuple[int, int, int] = (128, 128, 128)):
        """Initialize cardiac phantom."""
        super().__init__(matrix_size)
        self._build_phantom()

    def _build_phantom(self):
        """Construct simplified cardiac phantom."""
        # Thorax (elliptical cylinder)
        self.add_ellipsoid(EllipsoidParams(
            center=(0.0, 0.0, 0.0),
            axes=(0.8, 0.5, 0.9),
            angle=0,
            value=0.3  # Soft tissue background
        ))

        # Left ventricle myocardium (thick-walled ellipsoid)
        # Outer wall
        self.add_ellipsoid(EllipsoidParams(
            center=(0.1, 0.1, 0.0),
            axes=(0.25, 0.2, 0.3),
            angle=20,
            value=1.0  # High uptake in myocardium
        ))

        # LV cavity (subtract inner ellipsoid)
        self.add_ellipsoid(EllipsoidParams(
            center=(0.1, 0.1, 0.05),
            axes=(0.15, 0.12, 0.22),
            angle=20,
            value=-0.8  # Blood pool (lower activity)
        ))

        # Liver (high uptake)
        self.add_ellipsoid(EllipsoidParams(
            center=(0.0, -0.3, -0.4),
            axes=(0.35, 0.25, 0.2),
            angle=0,
            value=0.8
        ))

        # Simulated defect (reduced uptake region)
        self.add_ellipsoid(EllipsoidParams(
            center=(0.2, 0.15, 0.0),
            axes=(0.05, 0.04, 0.08),
            angle=20,
            value=-0.5  # Perfusion defect
        ))
