"""
Shim Coil Arrays for MRI Field Homogeneity.

Implements spherical harmonic decomposition and shim coil design
for correcting B0 field inhomogeneities.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field
from scipy.special import sph_harm
from scipy.optimize import minimize


class SphericalHarmonics:
    """
    Spherical harmonic field decomposition for shimming.

    B0 inhomogeneity is expanded in spherical harmonics:
    ΔB = Σ Σ (A_nm * cos(mφ) + B_nm * sin(mφ)) * P_n^m(cos θ) * r^n
    """

    def __init__(self, max_order: int = 3):
        """
        Initialize spherical harmonic calculator.

        Args:
            max_order: Maximum harmonic order (typically 2-4 for MRI)
        """
        self.max_order = max_order

        # Standard term names
        self.term_names = self._generate_term_names()

    def _generate_term_names(self) -> Dict[Tuple[int, int], str]:
        """Generate conventional names for spherical harmonic terms."""
        names = {
            (0, 0): 'Z0',    # Constant (B0 offset)
            (1, 0): 'Z1',    # Z linear (gradient)
            (1, 1): 'X',     # X linear
            (1, -1): 'Y',    # Y linear
            (2, 0): 'Z2',    # Z² (2nd order axial)
            (2, 1): 'ZX',    # ZX
            (2, -1): 'ZY',   # ZY
            (2, 2): 'X2-Y2', # X²-Y²
            (2, -2): '2XY',  # 2XY
            (3, 0): 'Z3',    # Z³
            (3, 1): 'Z2X',   # Z²X
            (3, -1): 'Z2Y',  # Z²Y
            (3, 2): 'Z(X2-Y2)',
            (3, -2): '2ZXY',
            (3, 3): 'X3',
            (3, -3): 'Y3',
        }
        return names

    def evaluate_term(self, n: int, m: int, x: np.ndarray,
                      y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """
        Evaluate a spherical harmonic term on a grid.

        Uses Cartesian coordinates for practical computation.

        Args:
            n: Harmonic degree (0, 1, 2, ...)
            m: Harmonic order (-n to +n)
            x, y, z: Coordinate arrays in meters

        Returns:
            Field pattern array (normalized)
        """
        r = np.sqrt(x**2 + y**2 + z**2)

        # Handle special cases using Cartesian expressions
        # These are more numerically stable than spherical coordinates

        if n == 0 and m == 0:
            return np.ones_like(x)

        elif n == 1:
            if m == 0:
                return z
            elif m == 1:
                return x
            elif m == -1:
                return y

        elif n == 2:
            if m == 0:
                return z**2 - 0.5 * (x**2 + y**2)  # Z2 = 2z² - x² - y²
            elif m == 1:
                return z * x
            elif m == -1:
                return z * y
            elif m == 2:
                return x**2 - y**2
            elif m == -2:
                return 2 * x * y

        elif n == 3:
            if m == 0:
                return z**3 - 1.5 * z * (x**2 + y**2)
            elif m == 1:
                return (4 * z**2 - x**2 - y**2) * x
            elif m == -1:
                return (4 * z**2 - x**2 - y**2) * y
            elif m == 2:
                return z * (x**2 - y**2)
            elif m == -2:
                return 2 * z * x * y
            elif m == 3:
                return x * (x**2 - 3 * y**2)
            elif m == -3:
                return y * (3 * x**2 - y**2)

        # General case (slower)
        r = np.sqrt(x**2 + y**2 + z**2)
        theta = np.arccos(z / (r + 1e-10))
        phi = np.arctan2(y, x)

        if m >= 0:
            return np.real(sph_harm(m, n, phi, theta)) * r**n
        else:
            return np.imag(sph_harm(-m, n, phi, theta)) * r**n

    def decompose_field(self, field_map: np.ndarray,
                        x: np.ndarray, y: np.ndarray, z: np.ndarray,
                        weights: Optional[np.ndarray] = None) -> Dict:
        """
        Decompose a field map into spherical harmonic coefficients.

        Args:
            field_map: 3D field inhomogeneity map in ppm
            x, y, z: Coordinate grids
            weights: Optional weighting array (e.g., for ROI masking)

        Returns:
            Dictionary with coefficient values for each term
        """
        if weights is None:
            weights = np.ones_like(field_map)

        coefficients = {}

        # Build design matrix
        n_points = np.sum(weights > 0)
        n_terms = sum(2*n + 1 for n in range(self.max_order + 1))

        A = np.zeros((n_points, n_terms))
        b = field_map[weights > 0].flatten()

        term_idx = 0
        term_order = []

        for n in range(self.max_order + 1):
            for m in range(-n, n + 1):
                pattern = self.evaluate_term(n, m, x, y, z)
                A[:, term_idx] = pattern[weights > 0].flatten()
                term_order.append((n, m))
                term_idx += 1

        # Solve least squares
        coeffs, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)

        # Build result dictionary
        for i, (n, m) in enumerate(term_order):
            name = self.term_names.get((n, m), f"({n},{m})")
            coefficients[name] = {
                'n': n,
                'm': m,
                'value': coeffs[i],
            }

        # Calculate reconstruction error
        reconstructed = A @ coeffs
        rms_error = np.sqrt(np.mean((b - reconstructed)**2))

        return {
            'coefficients': coefficients,
            'rms_error_ppm': rms_error,
            'peak_to_peak_original': np.max(b) - np.min(b),
            'peak_to_peak_residual': np.max(b - reconstructed) - np.min(b - reconstructed),
        }


@dataclass
class ShimChannel:
    """
    Single shim coil channel configuration.
    """

    name: str                          # Channel name (e.g., "Z2", "X2-Y2")
    harmonic_n: int                    # Spherical harmonic degree
    harmonic_m: int                    # Spherical harmonic order

    # Coil properties
    efficiency: float = 1.0            # Field per amp (μT/A or ppm/A at reference)
    max_current: float = 10.0          # Maximum current (A)
    inductance: float = 1e-3           # Inductance (H)
    resistance: float = 1.0            # Resistance (Ω)

    # Current state
    current: float = 0.0               # Current setting (A)

    @property
    def field_contribution(self) -> float:
        """Field contribution at current setting."""
        return self.efficiency * self.current

    @property
    def power_dissipation(self) -> float:
        """Power dissipation in watts."""
        return self.resistance * self.current**2


class ShimCoilArray:
    """
    Complete shim coil array for B0 homogeneity correction.

    Includes room-temperature resistive shim coils for lower-order
    terms and potentially superconducting shims for highest stability.
    """

    def __init__(self, max_order: int = 2,
                 include_linear: bool = False):
        """
        Initialize shim coil array.

        Args:
            max_order: Maximum spherical harmonic order
            include_linear: Include linear (gradient) shims
        """
        self.max_order = max_order
        self.include_linear = include_linear

        self.harmonics = SphericalHarmonics(max_order)
        self.channels: Dict[str, ShimChannel] = {}

        self._setup_channels()

    def _setup_channels(self):
        """Setup standard shim channels."""
        # Standard clinical shim coil set
        channel_specs = []

        # Linear terms (if included - usually handled by gradient coils)
        if self.include_linear:
            channel_specs.extend([
                ('X', 1, 1, 100.0, 5.0),    # 100 μT/A efficiency
                ('Y', 1, -1, 100.0, 5.0),
                ('Z1', 1, 0, 100.0, 5.0),
            ])

        # Second-order terms (standard)
        if self.max_order >= 2:
            channel_specs.extend([
                ('Z2', 2, 0, 20.0, 10.0),    # 20 μT/A/cm² typical
                ('ZX', 2, 1, 20.0, 10.0),
                ('ZY', 2, -1, 20.0, 10.0),
                ('X2-Y2', 2, 2, 20.0, 10.0),
                ('2XY', 2, -2, 20.0, 10.0),
            ])

        # Third-order terms (advanced)
        if self.max_order >= 3:
            channel_specs.extend([
                ('Z3', 3, 0, 5.0, 10.0),
                ('Z2X', 3, 1, 5.0, 10.0),
                ('Z2Y', 3, -1, 5.0, 10.0),
                ('Z(X2-Y2)', 3, 2, 5.0, 10.0),
                ('2ZXY', 3, -2, 5.0, 10.0),
                ('X3', 3, 3, 5.0, 10.0),
                ('Y3', 3, -3, 5.0, 10.0),
            ])

        for name, n, m, efficiency, max_current in channel_specs:
            self.channels[name] = ShimChannel(
                name=name,
                harmonic_n=n,
                harmonic_m=m,
                efficiency=efficiency,
                max_current=max_current,
            )

    def calculate_field_map(self, x: np.ndarray, y: np.ndarray,
                            z: np.ndarray) -> np.ndarray:
        """
        Calculate total shim field from all channels.

        Args:
            x, y, z: Coordinate grids

        Returns:
            Combined shim field map
        """
        field = np.zeros_like(x)

        for channel in self.channels.values():
            if channel.current != 0:
                pattern = self.harmonics.evaluate_term(
                    channel.harmonic_n, channel.harmonic_m, x, y, z
                )
                field += channel.efficiency * channel.current * pattern

        return field

    def auto_shim(self, field_map: np.ndarray,
                  x: np.ndarray, y: np.ndarray, z: np.ndarray,
                  mask: Optional[np.ndarray] = None) -> Dict:
        """
        Automatically calculate optimal shim currents.

        Args:
            field_map: Measured B0 inhomogeneity in ppm
            x, y, z: Coordinate grids
            mask: ROI mask for optimization

        Returns:
            Dictionary with optimal currents and expected improvement
        """
        if mask is None:
            mask = np.ones_like(field_map, dtype=bool)

        # Get field values in ROI
        b_measured = field_map[mask].flatten()

        # Build shim response matrix
        n_points = len(b_measured)
        n_channels = len(self.channels)

        H = np.zeros((n_points, n_channels))
        channel_names = list(self.channels.keys())

        for i, name in enumerate(channel_names):
            channel = self.channels[name]
            pattern = self.harmonics.evaluate_term(
                channel.harmonic_n, channel.harmonic_m, x, y, z
            )
            H[:, i] = channel.efficiency * pattern[mask].flatten()

        # Solve constrained least squares
        # Minimize ||H*I - b_target||² subject to |I| <= I_max
        # Target is to null the field: b_target = -b_measured

        def objective(currents):
            residual = H @ currents + b_measured
            return np.sum(residual**2)

        # Bounds for each channel
        bounds = []
        for name in channel_names:
            max_i = self.channels[name].max_current
            bounds.append((-max_i, max_i))

        # Initial guess (unconstrained least squares)
        I_init, _, _, _ = np.linalg.lstsq(H, -b_measured, rcond=None)
        I_init = np.clip(I_init, [b[0] for b in bounds], [b[1] for b in bounds])

        # Optimize
        result = minimize(objective, I_init, method='L-BFGS-B', bounds=bounds)
        optimal_currents = result.x

        # Apply optimal currents
        for i, name in enumerate(channel_names):
            self.channels[name].current = optimal_currents[i]

        # Calculate improvement
        original_inhomogeneity = np.std(b_measured)
        shimmed_field = H @ optimal_currents + b_measured
        shimmed_inhomogeneity = np.std(shimmed_field)

        return {
            'currents': {name: optimal_currents[i] for i, name in enumerate(channel_names)},
            'original_std_ppm': original_inhomogeneity,
            'shimmed_std_ppm': shimmed_inhomogeneity,
            'improvement_factor': original_inhomogeneity / shimmed_inhomogeneity if shimmed_inhomogeneity > 0 else float('inf'),
            'original_peak_to_peak': np.max(b_measured) - np.min(b_measured),
            'shimmed_peak_to_peak': np.max(shimmed_field) - np.min(shimmed_field),
        }

    def set_currents(self, currents: Dict[str, float]):
        """
        Set shim currents.

        Args:
            currents: Dictionary mapping channel names to current values
        """
        for name, current in currents.items():
            if name in self.channels:
                channel = self.channels[name]
                # Clamp to limits
                current = np.clip(current, -channel.max_current, channel.max_current)
                channel.current = current

    def get_currents(self) -> Dict[str, float]:
        """Get current settings for all channels."""
        return {name: channel.current for name, channel in self.channels.items()}

    def total_power(self) -> float:
        """Calculate total power dissipation in watts."""
        return sum(channel.power_dissipation for channel in self.channels.values())

    def get_status(self) -> Dict:
        """Get complete shim system status."""
        status = {
            'max_order': self.max_order,
            'num_channels': len(self.channels),
            'total_power_W': self.total_power(),
            'channels': {}
        }

        for name, channel in self.channels.items():
            status['channels'][name] = {
                'harmonic': f"({channel.harmonic_n}, {channel.harmonic_m})",
                'current_A': channel.current,
                'max_current_A': channel.max_current,
                'efficiency': channel.efficiency,
                'power_W': channel.power_dissipation,
                'utilization': abs(channel.current) / channel.max_current * 100,
            }

        return status


class PassiveShim:
    """
    Passive shimming using ferromagnetic material placement.

    Used for static correction of large-scale inhomogeneities.
    """

    def __init__(self, n_trays: int = 24, n_pockets_per_tray: int = 40):
        """
        Initialize passive shim system.

        Args:
            n_trays: Number of shim trays around bore
            n_pockets_per_tray: Number of shim pockets per tray
        """
        self.n_trays = n_trays
        self.n_pockets = n_pockets_per_tray

        # Shim piece properties
        self.piece_types = {
            'thin': {'thickness': 0.1e-3, 'field_per_piece': 0.1},   # ppm at center
            'medium': {'thickness': 0.3e-3, 'field_per_piece': 0.3},
            'thick': {'thickness': 0.5e-3, 'field_per_piece': 0.5},
        }

        # Current shim configuration
        self.shim_map = np.zeros((n_trays, n_pockets_per_tray))

    def calculate_optimal_placement(self, field_map: np.ndarray,
                                    target_homogeneity: float = 1.0) -> Dict:
        """
        Calculate optimal passive shim placement.

        This is a simplified algorithm; real passive shimming uses
        more sophisticated optimization.

        Args:
            field_map: Measured field map in ppm
            target_homogeneity: Target homogeneity in ppm

        Returns:
            Dictionary with recommended shim placement
        """
        # This would typically involve:
        # 1. Calculate sensitivity of each pocket to central field
        # 2. Use linear programming to find optimal piece placement
        # 3. Round to available piece thicknesses

        recommendations = {
            'total_pieces': 0,
            'placement': [],
            'estimated_improvement': 0,
        }

        return recommendations
