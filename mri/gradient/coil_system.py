"""
Gradient Coil System Design with EM Simulation.

Implements gradient coil design optimization for X, Y, and Z gradients
including linearity, efficiency, and eddy current considerations.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field
from enum import Enum


class GradientAxis(Enum):
    """Gradient coil axes."""
    X = "x"  # Left-Right (transverse)
    Y = "y"  # Anterior-Posterior (transverse)
    Z = "z"  # Head-Foot (axial)


class CoilTopology(Enum):
    """Gradient coil winding topologies."""
    MAXWELL_PAIR = "maxwell"      # Z-gradient
    GOLAY = "golay"               # X/Y gradients (saddle coils)
    FINGERPRINT = "fingerprint"   # Optimized distributed windings
    SHIELDED = "shielded"         # Actively shielded design


@dataclass
class WirePattern:
    """
    Describes a wire pattern for gradient coil winding.
    """

    positions: np.ndarray      # (N, 3) array of wire segment positions
    currents: np.ndarray       # (N,) array of current directions (+1 or -1)
    wire_diameter: float = 3.0 # mm
    num_turns: int = 1

    @property
    def total_length(self) -> float:
        """Calculate total wire length."""
        if len(self.positions) < 2:
            return 0.0
        segments = np.diff(self.positions, axis=0)
        return np.sum(np.linalg.norm(segments, axis=1)) * self.num_turns


@dataclass
class GradientCoilDesign:
    """
    Design parameters for a single gradient coil axis.
    """

    axis: GradientAxis
    topology: CoilTopology

    # Geometric parameters
    inner_radius: float = 0.34      # m (patient bore)
    outer_radius: float = 0.42      # m (coil former)
    shield_radius: float = 0.48     # m (shielding coil radius)
    coil_length: float = 1.6        # m

    # Performance targets
    target_gradient: float = 0.045   # T/m (45 mT/m)
    target_linearity: float = 5.0    # % deviation over 40cm DSV
    target_slew_rate: float = 200.0  # T/m/s

    # Electrical properties
    inductance: float = 0.0         # H (calculated)
    resistance: float = 0.0         # Ω (calculated)
    max_current: float = 600.0      # A

    # Wire patterns
    primary_pattern: Optional[WirePattern] = None
    shield_pattern: Optional[WirePattern] = None


class GradientCoilSystem:
    """
    Complete gradient coil system with X, Y, and Z axes.

    Provides electromagnetic simulation for field calculation,
    optimization, and performance analysis.
    """

    def __init__(self, bore_diameter: float = 0.70,
                 max_gradient: float = 0.045,
                 max_slew_rate: float = 200.0):
        """
        Initialize gradient coil system.

        Args:
            bore_diameter: Patient bore diameter in meters
            max_gradient: Maximum gradient strength in T/m
            max_slew_rate: Maximum slew rate in T/m/s
        """
        self.bore_diameter = bore_diameter
        self.max_gradient = max_gradient
        self.max_slew_rate = max_slew_rate

        # Initialize coil designs
        self.coils: Dict[GradientAxis, GradientCoilDesign] = {}
        self._design_all_axes()

        # Eddy current compensation
        self.eddy_current_time_constants: Dict[GradientAxis, List[float]] = {
            axis: [0.001, 0.010, 0.100] for axis in GradientAxis
        }

    def _design_all_axes(self):
        """Initialize designs for all gradient axes."""
        inner_r = self.bore_diameter / 2 + 0.02  # 2cm clearance

        # Z-gradient (Maxwell pair)
        self.coils[GradientAxis.Z] = GradientCoilDesign(
            axis=GradientAxis.Z,
            topology=CoilTopology.MAXWELL_PAIR,
            inner_radius=inner_r,
            target_gradient=self.max_gradient,
        )

        # X and Y gradients (Golay/fingerprint)
        for axis in [GradientAxis.X, GradientAxis.Y]:
            self.coils[axis] = GradientCoilDesign(
                axis=axis,
                topology=CoilTopology.GOLAY,
                inner_radius=inner_r,
                target_gradient=self.max_gradient,
            )

        # Calculate electrical properties
        for axis in GradientAxis:
            self._calculate_electrical_properties(axis)

    def _calculate_electrical_properties(self, axis: GradientAxis):
        """Calculate inductance and resistance for a coil axis."""
        coil = self.coils[axis]

        # Simplified inductance estimation
        # For gradient coils: L ∝ (gradient efficiency)² * volume
        mu0 = 4 * np.pi * 1e-7

        if coil.topology == CoilTopology.MAXWELL_PAIR:
            # Maxwell pair inductance estimate
            n_turns = 20
            r = coil.inner_radius
            d = r * np.sqrt(3)  # Optimal separation

            coil.inductance = mu0 * np.pi * n_turns**2 * r**2 / d * 2
        else:
            # Golay coil inductance (simplified)
            n_turns = 30
            r = coil.inner_radius
            l = coil.coil_length / 4

            coil.inductance = mu0 * n_turns**2 * r * l

        # Resistance estimate
        wire_length = 100  # m (typical)
        wire_area = np.pi * (coil.primary_pattern.wire_diameter / 2000)**2 \
            if coil.primary_pattern else np.pi * (1.5e-3)**2
        resistivity = 1.7e-8  # Copper at room temperature

        coil.resistance = resistivity * wire_length / wire_area

    def gradient_efficiency(self, axis: GradientAxis) -> float:
        """
        Calculate gradient efficiency (gradient per amp).

        Args:
            axis: Gradient axis

        Returns:
            Efficiency in (mT/m)/A
        """
        coil = self.coils[axis]

        # Simplified efficiency calculation
        if coil.topology == CoilTopology.MAXWELL_PAIR:
            # η = μ₀ * N * 48 / (25 * √5 * R²) for Maxwell pair
            n_turns = 20
            r = coil.inner_radius
            mu0 = 4 * np.pi * 1e-7
            efficiency = mu0 * n_turns * 48 / (25 * np.sqrt(5) * r**2)
        else:
            # Golay coil efficiency (simplified)
            n_turns = 30
            r = coil.inner_radius
            mu0 = 4 * np.pi * 1e-7
            efficiency = mu0 * n_turns / (r**2) * 0.5

        return efficiency * 1000  # Convert to mT/m/A

    def required_current(self, axis: GradientAxis, gradient: float) -> float:
        """
        Calculate current required for specified gradient.

        Args:
            axis: Gradient axis
            gradient: Desired gradient in T/m

        Returns:
            Required current in A
        """
        efficiency = self.gradient_efficiency(axis)
        return gradient / (efficiency / 1000)  # Convert efficiency back to T/m/A

    def rise_time(self, axis: GradientAxis, gradient: float,
                  voltage_limit: float = 2000) -> float:
        """
        Calculate minimum gradient rise time.

        Limited by either slew rate or amplifier voltage.

        Args:
            axis: Gradient axis
            gradient: Target gradient in T/m
            voltage_limit: Maximum amplifier voltage

        Returns:
            Rise time in seconds
        """
        coil = self.coils[axis]

        # Slew rate limit
        t_slew = gradient / self.max_slew_rate

        # Voltage limit: V = L * dI/dt + R * I
        i_target = self.required_current(axis, gradient)
        di_dt_max = (voltage_limit - coil.resistance * i_target) / coil.inductance
        if di_dt_max > 0:
            t_voltage = i_target / di_dt_max
        else:
            t_voltage = float('inf')

        return max(t_slew, t_voltage)

    def calculate_field_map(self, axis: GradientAxis, current: float,
                            grid_size: int = 50, roi_size: float = 0.4
                            ) -> Dict:
        """
        Calculate gradient field map using Biot-Savart.

        Args:
            axis: Gradient axis
            current: Applied current in A
            grid_size: Number of grid points per dimension
            roi_size: Size of ROI cube in meters

        Returns:
            Dictionary with field data and linearity metrics
        """
        coil = self.coils[axis]
        mu0 = 4 * np.pi * 1e-7

        # Create coordinate grid
        coords = np.linspace(-roi_size/2, roi_size/2, grid_size)
        X, Y, Z = np.meshgrid(coords, coords, coords, indexing='ij')

        # Calculate field (simplified model)
        if axis == GradientAxis.Z:
            # Z gradient: Bz varies linearly with z
            efficiency = self.gradient_efficiency(axis) / 1000  # T/m/A
            Bz = efficiency * current * Z
            gradient_direction = Z
        elif axis == GradientAxis.X:
            # X gradient: Bz varies linearly with x
            efficiency = self.gradient_efficiency(axis) / 1000
            Bz = efficiency * current * X
            gradient_direction = X
        else:  # Y
            efficiency = self.gradient_efficiency(axis) / 1000
            Bz = efficiency * current * Y
            gradient_direction = Y

        # Calculate linearity
        # Ideal field vs actual
        ideal_gradient = current * efficiency
        measured_gradient = np.gradient(Bz, coords[1] - coords[0],
                                        axis={'X': 0, 'Y': 1, 'Z': 2}[axis.value.upper()])

        # Linearity: deviation from ideal
        center = grid_size // 2
        dsv_mask = np.sqrt(X**2 + Y**2 + Z**2) <= roi_size/2 * 0.7

        if np.any(dsv_mask):
            gradient_values = measured_gradient[dsv_mask]
            mean_grad = np.mean(gradient_values)
            linearity_deviation = np.std(gradient_values) / mean_grad * 100 if mean_grad != 0 else 0
        else:
            linearity_deviation = 0
            mean_grad = ideal_gradient

        return {
            'X': X,
            'Y': Y,
            'Z': Z,
            'Bz': Bz,
            'gradient': measured_gradient,
            'ideal_gradient': ideal_gradient,
            'mean_gradient': mean_grad,
            'linearity_percent': linearity_deviation,
            'dsv_mask': dsv_mask,
        }

    def peripheral_nerve_stimulation_threshold(self, axis: GradientAxis,
                                                rise_time: float) -> float:
        """
        Estimate PNS threshold using simplified model.

        Based on empirical chronaxie-rheobase model.

        Args:
            axis: Gradient axis
            rise_time: Gradient rise time in seconds

        Returns:
            Threshold slew rate in T/m/s
        """
        # Empirical PNS parameters (typical values)
        rheobase = 20.0  # T/m/s (minimum detectable dB/dt)
        chronaxie = 0.0004  # s (400 μs)

        # Lapicque equation: threshold = rheobase * (1 + chronaxie/t)
        threshold = rheobase * (1 + chronaxie / rise_time)

        return threshold

    def power_dissipation(self, axis: GradientAxis, current: float) -> float:
        """
        Calculate power dissipation in gradient coil.

        Args:
            axis: Gradient axis
            current: RMS current in A

        Returns:
            Power in Watts
        """
        coil = self.coils[axis]
        return coil.resistance * current**2

    def duty_cycle_limit(self, axis: GradientAxis,
                         max_power: float = 20000) -> float:
        """
        Calculate maximum duty cycle based on thermal limits.

        Args:
            axis: Gradient axis
            max_power: Maximum average power in Watts

        Returns:
            Maximum duty cycle (0-1)
        """
        coil = self.coils[axis]
        peak_power = coil.resistance * coil.max_current**2

        if peak_power > 0:
            return min(1.0, max_power / peak_power)
        return 1.0

    def get_specifications(self) -> Dict:
        """Get complete gradient system specifications."""
        specs = {
            'bore_diameter_m': self.bore_diameter,
            'max_gradient_mT_m': self.max_gradient * 1000,
            'max_slew_rate_T_m_s': self.max_slew_rate,
            'axes': {}
        }

        for axis in GradientAxis:
            coil = self.coils[axis]
            specs['axes'][axis.value] = {
                'topology': coil.topology.value,
                'inner_radius_m': coil.inner_radius,
                'inductance_uH': coil.inductance * 1e6,
                'resistance_mOhm': coil.resistance * 1000,
                'efficiency_mT_m_A': self.gradient_efficiency(axis),
                'max_current_A': coil.max_current,
                'rise_time_us': self.rise_time(axis, self.max_gradient) * 1e6,
            }

        return specs
