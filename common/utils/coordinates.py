"""
Coordinate system transformations for medical imaging.
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class Orientation(Enum):
    """Standard patient orientations."""
    HEAD_FIRST_SUPINE = "HFS"
    HEAD_FIRST_PRONE = "HFP"
    FEET_FIRST_SUPINE = "FFS"
    FEET_FIRST_PRONE = "FFP"


class SliceOrientation(Enum):
    """Standard imaging slice orientations."""
    AXIAL = "axial"       # Transverse
    SAGITTAL = "sagittal"
    CORONAL = "coronal"
    OBLIQUE = "oblique"


@dataclass
class PatientCoordinates:
    """
    Patient coordinate system following DICOM conventions.

    X: Patient's left (+) to right (-)
    Y: Patient's posterior (+) to anterior (-)
    Z: Patient's inferior (+) to superior (-)
    """

    position: np.ndarray  # (x, y, z) in mm
    orientation: Orientation = Orientation.HEAD_FIRST_SUPINE

    def to_scanner_coords(self, scanner_origin: np.ndarray,
                          rotation_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Transform patient coordinates to scanner coordinates.

        Args:
            scanner_origin: Scanner isocenter in patient coords
            rotation_matrix: Optional 3x3 rotation matrix

        Returns:
            Scanner coordinates
        """
        relative = self.position - scanner_origin

        if rotation_matrix is not None:
            return rotation_matrix @ relative

        return relative

    @classmethod
    def from_scanner_coords(cls, scanner_coords: np.ndarray,
                           scanner_origin: np.ndarray,
                           orientation: Orientation = Orientation.HEAD_FIRST_SUPINE
                           ) -> 'PatientCoordinates':
        """Create patient coordinates from scanner coordinates."""
        patient_pos = scanner_coords + scanner_origin
        return cls(position=patient_pos, orientation=orientation)


class CoordinateTransform:
    """
    Handles coordinate transformations between imaging spaces.
    """

    def __init__(self, matrix_size: Tuple[int, int, int],
                 voxel_size: Tuple[float, float, float],
                 origin: Tuple[float, float, float] = (0, 0, 0)):
        """
        Initialize coordinate transformer.

        Args:
            matrix_size: Image matrix dimensions (nx, ny, nz)
            voxel_size: Voxel dimensions in mm (dx, dy, dz)
            origin: World coordinate of first voxel
        """
        self.matrix_size = np.array(matrix_size)
        self.voxel_size = np.array(voxel_size)
        self.origin = np.array(origin)

        # Affine transformation matrix (4x4)
        self._affine = self._build_affine()

    def _build_affine(self) -> np.ndarray:
        """Build 4x4 affine transformation matrix."""
        affine = np.eye(4)
        affine[:3, :3] = np.diag(self.voxel_size)
        affine[:3, 3] = self.origin
        return affine

    @property
    def affine(self) -> np.ndarray:
        """Get the 4x4 affine transformation matrix."""
        return self._affine.copy()

    def voxel_to_world(self, voxel_coords: np.ndarray) -> np.ndarray:
        """
        Convert voxel indices to world coordinates.

        Args:
            voxel_coords: Voxel indices (i, j, k) or array of shape (N, 3)

        Returns:
            World coordinates in mm
        """
        coords = np.atleast_2d(voxel_coords)

        # Add homogeneous coordinate
        ones = np.ones((coords.shape[0], 1))
        homogeneous = np.hstack([coords, ones])

        # Apply affine transform
        world = (self._affine @ homogeneous.T).T

        # Remove homogeneous coordinate
        result = world[:, :3]

        if voxel_coords.ndim == 1:
            return result.flatten()
        return result

    def world_to_voxel(self, world_coords: np.ndarray) -> np.ndarray:
        """
        Convert world coordinates to voxel indices.

        Args:
            world_coords: World coordinates in mm

        Returns:
            Voxel indices (may be non-integer)
        """
        coords = np.atleast_2d(world_coords)

        # Add homogeneous coordinate
        ones = np.ones((coords.shape[0], 1))
        homogeneous = np.hstack([coords, ones])

        # Apply inverse affine transform
        inv_affine = np.linalg.inv(self._affine)
        voxel = (inv_affine @ homogeneous.T).T

        result = voxel[:, :3]

        if world_coords.ndim == 1:
            return result.flatten()
        return result

    def world_to_voxel_nearest(self, world_coords: np.ndarray) -> np.ndarray:
        """Convert world coordinates to nearest voxel indices."""
        return np.round(self.world_to_voxel(world_coords)).astype(int)

    def is_inside(self, voxel_coords: np.ndarray) -> np.ndarray:
        """Check if voxel coordinates are inside the volume."""
        coords = np.atleast_2d(voxel_coords)
        inside = np.all((coords >= 0) & (coords < self.matrix_size), axis=1)

        if voxel_coords.ndim == 1:
            return inside[0]
        return inside

    def field_of_view(self) -> np.ndarray:
        """Get field of view in mm."""
        return self.matrix_size * self.voxel_size


class GantryGeometry:
    """
    Gantry geometry for CT and PET/SPECT systems.
    """

    def __init__(self, source_to_isocenter: float,
                 detector_to_isocenter: float,
                 n_detector_elements: int,
                 detector_element_size: float):
        """
        Initialize gantry geometry.

        Args:
            source_to_isocenter: Source to isocenter distance in mm
            detector_to_isocenter: Detector to isocenter distance in mm
            n_detector_elements: Number of detector elements
            detector_element_size: Size of detector elements in mm
        """
        self.sid = source_to_isocenter  # Source-isocenter distance
        self.did = detector_to_isocenter  # Detector-isocenter distance
        self.sdd = source_to_isocenter + detector_to_isocenter  # Source-detector distance
        self.n_elements = n_detector_elements
        self.element_size = detector_element_size

        # Derived parameters
        self.fan_angle = 2 * np.arctan(
            (n_detector_elements * detector_element_size / 2) / self.sdd
        )
        self.magnification = self.sdd / self.sid

    def source_position(self, gantry_angle: float) -> np.ndarray:
        """
        Calculate source position for given gantry angle.

        Args:
            gantry_angle: Gantry rotation angle in radians

        Returns:
            Source position (x, y, z) in mm
        """
        return np.array([
            self.sid * np.cos(gantry_angle),
            self.sid * np.sin(gantry_angle),
            0.0
        ])

    def detector_positions(self, gantry_angle: float) -> np.ndarray:
        """
        Calculate detector element positions for given gantry angle.

        Args:
            gantry_angle: Gantry rotation angle in radians

        Returns:
            Array of detector positions, shape (n_elements, 3)
        """
        # Detector center opposite to source
        detector_center = -self.did * np.array([
            np.cos(gantry_angle),
            np.sin(gantry_angle),
            0.0
        ])

        # Detector element positions along arc
        element_indices = np.arange(self.n_elements) - (self.n_elements - 1) / 2
        element_angles = element_indices * self.element_size / self.sdd

        positions = np.zeros((self.n_elements, 3))
        for i, angle in enumerate(element_angles):
            total_angle = gantry_angle + np.pi + angle
            positions[i] = self.did * np.array([
                np.cos(total_angle),
                np.sin(total_angle),
                0.0
            ])

        return positions

    def ray_to_detector(self, gantry_angle: float, detector_index: int
                        ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get ray from source to specific detector element.

        Args:
            gantry_angle: Gantry angle in radians
            detector_index: Detector element index

        Returns:
            Tuple of (ray_origin, ray_direction)
        """
        source = self.source_position(gantry_angle)
        detectors = self.detector_positions(gantry_angle)
        detector = detectors[detector_index]

        direction = detector - source
        direction = direction / np.linalg.norm(direction)

        return source, direction


class HelicalGeometry(GantryGeometry):
    """
    Extended geometry for helical CT scanning.
    """

    def __init__(self, source_to_isocenter: float,
                 detector_to_isocenter: float,
                 n_detector_elements: int,
                 detector_element_size: float,
                 n_detector_rows: int,
                 row_spacing: float,
                 pitch: float = 1.0):
        """
        Initialize helical geometry.

        Args:
            pitch: Helical pitch (table travel per rotation / beam width)
        """
        super().__init__(source_to_isocenter, detector_to_isocenter,
                        n_detector_elements, detector_element_size)

        self.n_rows = n_detector_rows
        self.row_spacing = row_spacing
        self.pitch = pitch

        # Beam width (collimation)
        self.beam_width = n_detector_rows * row_spacing

        # Table speed for given pitch
        self.table_speed_per_rotation = pitch * self.beam_width

    def source_position_helical(self, gantry_angle: float,
                                 table_position: float) -> np.ndarray:
        """Get source position including table translation."""
        pos = self.source_position(gantry_angle)
        pos[2] = table_position
        return pos

    def z_interpolation_weights(self, z_position: float,
                                gantry_angle: float) -> Tuple[float, float, float]:
        """
        Calculate z-interpolation weights for helical reconstruction.

        Returns weights for 180° and 360° linear interpolation.
        """
        # Z position of source at current and ±180° angles
        z_current = gantry_angle / (2 * np.pi) * self.table_speed_per_rotation
        z_opposite = z_current + self.table_speed_per_rotation / 2

        # Weight based on distance to target z
        d1 = abs(z_position - z_current)
        d2 = abs(z_position - z_opposite)

        total = d1 + d2
        if total > 0:
            w1 = 1 - d1 / total
            w2 = 1 - d2 / total
        else:
            w1, w2 = 0.5, 0.5

        return w1, w2, z_opposite
