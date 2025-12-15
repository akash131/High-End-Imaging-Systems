"""
Iterative CT Reconstruction Algorithms.

Implements iterative reconstruction methods including
SIRT, SART, and Model-Based Iterative Reconstruction (MBIR).
"""

import numpy as np
from typing import Tuple, Optional, Dict, Callable
from dataclasses import dataclass
from enum import Enum


class IterativeMethod(Enum):
    """Iterative reconstruction methods."""
    SIRT = "sirt"         # Simultaneous Iterative Reconstruction
    SART = "sart"         # Simultaneous Algebraic Reconstruction
    CGLS = "cgls"         # Conjugate Gradient Least Squares
    MLEM = "mlem"         # Maximum Likelihood Expectation Maximization
    OSEM = "osem"         # Ordered Subsets EM
    MBIR = "mbir"         # Model-Based Iterative Reconstruction


@dataclass
class IterativeConfig:
    """Configuration for iterative reconstruction."""

    method: IterativeMethod = IterativeMethod.SIRT
    max_iterations: int = 50
    convergence_threshold: float = 1e-4

    # Regularization
    regularization_strength: float = 0.01
    regularization_type: str = "tv"  # 'tv' (total variation), 'quadratic', 'huber'

    # OSEM-specific
    n_subsets: int = 10

    # Constraints
    enforce_positivity: bool = True
    min_value: float = -1000  # HU
    max_value: float = 3000   # HU


class ForwardProjector:
    """
    Forward projector for iterative reconstruction.

    Calculates line integrals through the image volume.
    """

    def __init__(self, n_pixels: int, pixel_size: float,
                 n_detectors: int, n_views: int):
        """
        Initialize forward projector.

        Args:
            n_pixels: Image matrix size
            pixel_size: Pixel size in mm
            n_detectors: Number of detector elements
            n_views: Number of projection views
        """
        self.n_pixels = n_pixels
        self.pixel_size = pixel_size
        self.n_detectors = n_detectors
        self.n_views = n_views

        self.fov = n_pixels * pixel_size
        self.angles = np.linspace(0, np.pi, n_views, endpoint=False)

        # Precompute geometry
        self._setup_geometry()

    def _setup_geometry(self):
        """Setup projection geometry."""
        # Image coordinates
        coords = np.linspace(-self.fov/2, self.fov/2, self.n_pixels)
        self.x, self.y = np.meshgrid(coords, coords, indexing='ij')

        # Detector positions
        self.detector_pos = np.linspace(-self.fov/2, self.fov/2, self.n_detectors)

    def forward(self, image: np.ndarray) -> np.ndarray:
        """
        Forward project image to sinogram.

        Args:
            image: Input image (n_pixels, n_pixels)

        Returns:
            Sinogram (n_views, n_detectors)
        """
        sinogram = np.zeros((self.n_views, self.n_detectors))

        for i, theta in enumerate(self.angles):
            # Rotate image coordinates
            t = self.x * np.cos(theta) + self.y * np.sin(theta)

            # Project (integrate along perpendicular direction)
            for j, det_pos in enumerate(self.detector_pos):
                # Find pixels contributing to this ray
                # Simple nearest-neighbor for demonstration
                mask = np.abs(t - det_pos) < self.pixel_size
                sinogram[i, j] = np.sum(image[mask]) * self.pixel_size

        return sinogram

    def backward(self, sinogram: np.ndarray) -> np.ndarray:
        """
        Backproject sinogram to image (transpose operation).

        Args:
            sinogram: Input sinogram (n_views, n_detectors)

        Returns:
            Backprojected image (n_pixels, n_pixels)
        """
        image = np.zeros((self.n_pixels, self.n_pixels))

        for i, theta in enumerate(self.angles):
            t = self.x * np.cos(theta) + self.y * np.sin(theta)

            # Interpolate sinogram values to image grid
            proj_interp = np.interp(
                t.flatten(), self.detector_pos, sinogram[i]
            ).reshape(self.n_pixels, self.n_pixels)

            image += proj_interp

        return image


class Regularizer:
    """
    Regularization functions for iterative reconstruction.
    """

    @staticmethod
    def total_variation_gradient(image: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
        """
        Compute gradient of total variation regularization.

        TV(x) = Σ √(Δx² + Δy² + ε²)

        Args:
            image: Input image
            epsilon: Small constant for numerical stability

        Returns:
            Gradient of TV with respect to image
        """
        # Finite differences
        dx = np.diff(image, axis=0, append=image[-1:, :])
        dy = np.diff(image, axis=1, append=image[:, -1:])

        # Gradient magnitude
        grad_mag = np.sqrt(dx**2 + dy**2 + epsilon**2)

        # TV gradient
        tv_grad = np.zeros_like(image)

        # Derivative with respect to each pixel
        tv_grad -= dx / grad_mag
        tv_grad += np.roll(dx / grad_mag, 1, axis=0)
        tv_grad -= dy / grad_mag
        tv_grad += np.roll(dy / grad_mag, 1, axis=1)

        return tv_grad

    @staticmethod
    def quadratic_gradient(image: np.ndarray) -> np.ndarray:
        """
        Compute gradient of quadratic regularization (Tikhonov).

        R(x) = ||∇x||²

        Args:
            image: Input image

        Returns:
            Gradient (Laplacian)
        """
        # Discrete Laplacian
        laplacian = (
            -4 * image +
            np.roll(image, 1, axis=0) + np.roll(image, -1, axis=0) +
            np.roll(image, 1, axis=1) + np.roll(image, -1, axis=1)
        )

        return -2 * laplacian

    @staticmethod
    def huber_gradient(image: np.ndarray, delta: float = 10.0) -> np.ndarray:
        """
        Compute gradient of Huber penalty.

        Huber penalty is quadratic for small gradients, linear for large.

        Args:
            image: Input image
            delta: Transition point between quadratic and linear

        Returns:
            Gradient of Huber penalty
        """
        dx = np.diff(image, axis=0, append=image[-1:, :])
        dy = np.diff(image, axis=1, append=image[:, -1:])

        grad_mag = np.sqrt(dx**2 + dy**2)

        # Huber derivative
        scale = np.where(grad_mag <= delta, 1.0, delta / grad_mag)

        huber_grad = np.zeros_like(image)
        huber_grad -= scale * dx
        huber_grad += np.roll(scale * dx, 1, axis=0)
        huber_grad -= scale * dy
        huber_grad += np.roll(scale * dy, 1, axis=1)

        return huber_grad


class IterativeReconstructor:
    """
    Iterative CT reconstruction with various algorithms.
    """

    def __init__(self, n_pixels: int = 512,
                 pixel_size: float = 0.5,
                 config: IterativeConfig = None):
        """
        Initialize iterative reconstructor.

        Args:
            n_pixels: Image matrix size
            pixel_size: Pixel size in mm
            config: Reconstruction configuration
        """
        self.n_pixels = n_pixels
        self.pixel_size = pixel_size
        self.config = config or IterativeConfig()

        self.regularizer = Regularizer()
        self._projector: Optional[ForwardProjector] = None

    def _get_regularization_gradient(self, image: np.ndarray) -> np.ndarray:
        """Get regularization gradient based on config."""
        if self.config.regularization_type == 'tv':
            return self.regularizer.total_variation_gradient(image)
        elif self.config.regularization_type == 'quadratic':
            return self.regularizer.quadratic_gradient(image)
        elif self.config.regularization_type == 'huber':
            return self.regularizer.huber_gradient(image)
        else:
            return np.zeros_like(image)

    def reconstruct_sirt(self, sinogram: np.ndarray,
                         initial: np.ndarray = None,
                         callback: Callable = None) -> Tuple[np.ndarray, Dict]:
        """
        SIRT reconstruction.

        Args:
            sinogram: Input sinogram
            initial: Initial image estimate
            callback: Optional callback function(iteration, image, residual)

        Returns:
            Tuple of (reconstructed image, convergence info)
        """
        n_views, n_detectors = sinogram.shape

        # Initialize projector
        self._projector = ForwardProjector(
            self.n_pixels, self.pixel_size, n_detectors, n_views
        )

        # Initial estimate
        if initial is None:
            image = np.zeros((self.n_pixels, self.n_pixels))
        else:
            image = initial.copy()

        # Compute normalization factors
        ones_image = np.ones((self.n_pixels, self.n_pixels))
        ones_sino = np.ones((n_views, n_detectors))

        row_sums = self._projector.forward(ones_image) + 1e-10
        col_sums = self._projector.backward(ones_sino) + 1e-10

        # SIRT iteration
        residuals = []
        for iteration in range(self.config.max_iterations):
            # Forward project
            projected = self._projector.forward(image)

            # Compute residual
            residual = sinogram - projected
            residual_norm = np.sqrt(np.mean(residual**2))
            residuals.append(residual_norm)

            # Backproject weighted residual
            weighted_residual = residual / row_sums
            update = self._projector.backward(weighted_residual) / col_sums

            # Add regularization
            if self.config.regularization_strength > 0:
                reg_grad = self._get_regularization_gradient(image)
                update -= self.config.regularization_strength * reg_grad

            # Update image
            image += update

            # Apply constraints
            if self.config.enforce_positivity:
                image = np.maximum(image, self.config.min_value / 1000)
            image = np.clip(image, self.config.min_value / 1000,
                           self.config.max_value / 1000)

            # Callback
            if callback:
                callback(iteration, image, residual_norm)

            # Check convergence
            if iteration > 0 and abs(residuals[-1] - residuals[-2]) < self.config.convergence_threshold:
                break

        # Convert to HU
        mu_water = 0.02
        image_hu = 1000 * (image - mu_water) / mu_water

        return image_hu, {'residuals': residuals, 'iterations': iteration + 1}

    def reconstruct_osem(self, sinogram: np.ndarray,
                         initial: np.ndarray = None) -> Tuple[np.ndarray, Dict]:
        """
        Ordered Subsets Expectation Maximization reconstruction.

        Args:
            sinogram: Input sinogram
            initial: Initial image estimate

        Returns:
            Tuple of (reconstructed image, convergence info)
        """
        n_views, n_detectors = sinogram.shape

        self._projector = ForwardProjector(
            self.n_pixels, self.pixel_size, n_detectors, n_views
        )

        # Initial estimate (uniform positive)
        if initial is None:
            image = np.ones((self.n_pixels, self.n_pixels)) * 0.01
        else:
            image = np.maximum(initial, 1e-10)

        # Create subsets
        n_subsets = min(self.config.n_subsets, n_views)
        subset_size = n_views // n_subsets

        residuals = []
        for iteration in range(self.config.max_iterations):
            for subset in range(n_subsets):
                # Get subset indices
                start_idx = subset * subset_size
                end_idx = start_idx + subset_size
                view_indices = range(start_idx, end_idx)

                # Subset sinogram
                subset_sino = sinogram[start_idx:end_idx, :]

                # Forward project (subset only)
                # Simplified - using full projection for demo
                projected = self._projector.forward(image)
                subset_projected = projected[start_idx:end_idx, :]

                # Ratio update
                ratio = subset_sino / (subset_projected + 1e-10)

                # Backproject ratio
                full_ratio = np.zeros_like(sinogram)
                full_ratio[start_idx:end_idx, :] = ratio
                correction = self._projector.backward(full_ratio)

                # Sensitivity image (subset)
                ones_subset = np.zeros_like(sinogram)
                ones_subset[start_idx:end_idx, :] = 1
                sensitivity = self._projector.backward(ones_subset) + 1e-10

                # MLEM update
                image *= correction / sensitivity

                # Constraints
                image = np.maximum(image, 1e-10)

            # Compute full residual
            full_projected = self._projector.forward(image)
            residual_norm = np.sqrt(np.mean((sinogram - full_projected)**2))
            residuals.append(residual_norm)

            # Check convergence
            if iteration > 0 and abs(residuals[-1] - residuals[-2]) < self.config.convergence_threshold:
                break

        # Convert to HU
        mu_water = 0.02
        image_hu = 1000 * (image - mu_water) / mu_water

        return image_hu, {'residuals': residuals, 'iterations': iteration + 1}

    def reconstruct(self, sinogram: np.ndarray,
                    initial: np.ndarray = None) -> Tuple[np.ndarray, Dict]:
        """
        Reconstruct using configured method.

        Args:
            sinogram: Input sinogram
            initial: Initial image estimate

        Returns:
            Tuple of (reconstructed image, convergence info)
        """
        if self.config.method == IterativeMethod.SIRT:
            return self.reconstruct_sirt(sinogram, initial)
        elif self.config.method in [IterativeMethod.MLEM, IterativeMethod.OSEM]:
            return self.reconstruct_osem(sinogram, initial)
        else:
            return self.reconstruct_sirt(sinogram, initial)


class ModelBasedIterativeReconstruction(IterativeReconstructor):
    """
    Model-Based Iterative Reconstruction (MBIR).

    Incorporates physics models and statistical noise modeling.
    """

    def __init__(self, n_pixels: int = 512, pixel_size: float = 0.5,
                 config: IterativeConfig = None):
        """Initialize MBIR."""
        if config is None:
            config = IterativeConfig(method=IterativeMethod.MBIR)
        super().__init__(n_pixels, pixel_size, config)

        # Statistical weights (inverse variance)
        self._weights: Optional[np.ndarray] = None

    def set_statistical_weights(self, sinogram: np.ndarray,
                                blank_scan: np.ndarray):
        """
        Compute statistical weights from blank scan.

        Args:
            sinogram: Measured sinogram
            blank_scan: Blank (air) scan for normalization
        """
        # Weight = transmitted intensity (higher counts = higher confidence)
        transmission = np.exp(-sinogram)
        self._weights = blank_scan * transmission

    def reconstruct_mbir(self, sinogram: np.ndarray,
                         initial: np.ndarray = None) -> Tuple[np.ndarray, Dict]:
        """
        MBIR reconstruction with penalized weighted least squares.

        Minimizes: Σ wi(yi - [Ax]i)² + λR(x)

        Args:
            sinogram: Input sinogram
            initial: Initial estimate

        Returns:
            Tuple of (reconstructed image, convergence info)
        """
        n_views, n_detectors = sinogram.shape

        self._projector = ForwardProjector(
            self.n_pixels, self.pixel_size, n_detectors, n_views
        )

        # Initial estimate
        if initial is None:
            image = np.zeros((self.n_pixels, self.n_pixels))
        else:
            image = initial.copy()

        # Statistical weights
        if self._weights is None:
            weights = np.ones_like(sinogram)
        else:
            weights = self._weights

        # Optimization using coordinate descent
        residuals = []
        for iteration in range(self.config.max_iterations):
            # Forward project
            projected = self._projector.forward(image)

            # Weighted residual
            residual = weights * (sinogram - projected)
            residual_norm = np.sqrt(np.mean(residual**2))
            residuals.append(residual_norm)

            # Gradient of data fidelity term
            weighted_residual_sino = weights * residual
            data_grad = -self._projector.backward(weighted_residual_sino)

            # Regularization gradient
            reg_grad = self._get_regularization_gradient(image)

            # Total gradient
            gradient = data_grad + self.config.regularization_strength * reg_grad

            # Line search for step size
            step_size = 0.1  # Fixed step for simplicity

            # Update
            image -= step_size * gradient

            # Constraints
            if self.config.enforce_positivity:
                image = np.maximum(image, 0)
            image = np.clip(image, self.config.min_value / 1000,
                           self.config.max_value / 1000)

            # Check convergence
            if iteration > 0:
                relative_change = abs(residuals[-1] - residuals[-2]) / (residuals[-2] + 1e-10)
                if relative_change < self.config.convergence_threshold:
                    break

        # Convert to HU
        mu_water = 0.02
        image_hu = 1000 * (image - mu_water) / mu_water

        return image_hu, {
            'residuals': residuals,
            'iterations': iteration + 1,
            'final_residual': residuals[-1],
        }

    def reconstruct(self, sinogram: np.ndarray,
                    initial: np.ndarray = None) -> Tuple[np.ndarray, Dict]:
        """MBIR reconstruction."""
        return self.reconstruct_mbir(sinogram, initial)
