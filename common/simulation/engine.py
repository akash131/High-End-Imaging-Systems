"""
Core simulation engine for medical imaging.
"""

import numpy as np
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import time


@dataclass
class SimulationConfig:
    """Configuration parameters for imaging simulation."""

    # Spatial resolution
    matrix_size: tuple = (256, 256, 256)
    voxel_size: tuple = (1.0, 1.0, 1.0)  # mm

    # Temporal parameters
    time_steps: int = 1000
    dt: float = 1e-6  # seconds

    # Random seed for reproducibility
    seed: Optional[int] = None

    # Performance settings
    use_gpu: bool = False
    num_threads: int = 4

    # Output settings
    save_intermediate: bool = False
    output_dtype: np.dtype = np.float32


class SimulationEngine:
    """
    Main simulation engine coordinating imaging system components.
    """

    def __init__(self, config: SimulationConfig = None):
        """
        Initialize the simulation engine.

        Args:
            config: Simulation configuration parameters
        """
        self.config = config or SimulationConfig()
        self._rng = np.random.default_rng(self.config.seed)

        # Component registry
        self._components: Dict[str, 'ImagingComponent'] = {}
        self._event_callbacks: Dict[str, List[Callable]] = {}

        # Simulation state
        self._current_time = 0.0
        self._is_running = False
        self._results: Dict[str, Any] = {}

    def register_component(self, name: str, component: 'ImagingComponent'):
        """Register an imaging component with the engine."""
        self._components[name] = component
        component.set_engine(self)

    def get_component(self, name: str) -> Optional['ImagingComponent']:
        """Retrieve a registered component by name."""
        return self._components.get(name)

    def add_event_callback(self, event_type: str, callback: Callable):
        """Register a callback for simulation events."""
        if event_type not in self._event_callbacks:
            self._event_callbacks[event_type] = []
        self._event_callbacks[event_type].append(callback)

    def emit_event(self, event_type: str, data: Any = None):
        """Emit an event to all registered callbacks."""
        for callback in self._event_callbacks.get(event_type, []):
            callback(data)

    def initialize(self):
        """Initialize all components for simulation."""
        for name, component in self._components.items():
            component.initialize()
        self._current_time = 0.0
        self.emit_event('initialization_complete')

    def run(self, duration: Optional[float] = None) -> Dict[str, Any]:
        """
        Run the simulation.

        Args:
            duration: Simulation duration in seconds (uses config if None)

        Returns:
            Dictionary of simulation results
        """
        if duration is None:
            duration = self.config.time_steps * self.config.dt

        self._is_running = True
        self._results = {}
        start_time = time.time()

        self.emit_event('simulation_start', {'duration': duration})

        try:
            step = 0
            while self._current_time < duration and self._is_running:
                # Update all components
                for name, component in self._components.items():
                    component.update(self._current_time, self.config.dt)

                self._current_time += self.config.dt
                step += 1

                # Progress reporting
                if step % 100 == 0:
                    progress = self._current_time / duration * 100
                    self.emit_event('progress', {'percent': progress, 'step': step})

        except KeyboardInterrupt:
            self._is_running = False

        # Collect results from all components
        for name, component in self._components.items():
            self._results[name] = component.get_results()

        elapsed = time.time() - start_time
        self._results['metadata'] = {
            'elapsed_time': elapsed,
            'total_steps': step,
            'simulation_duration': self._current_time,
        }

        self.emit_event('simulation_complete', self._results)
        return self._results

    def stop(self):
        """Stop the running simulation."""
        self._is_running = False

    @property
    def current_time(self) -> float:
        """Get current simulation time."""
        return self._current_time

    @property
    def random_generator(self) -> np.random.Generator:
        """Get the random number generator."""
        return self._rng


class ImagingComponent(ABC):
    """
    Abstract base class for imaging system components.
    """

    def __init__(self, name: str):
        """Initialize the component."""
        self.name = name
        self._engine: Optional[SimulationEngine] = None
        self._initialized = False

    def set_engine(self, engine: SimulationEngine):
        """Set the parent simulation engine."""
        self._engine = engine

    @abstractmethod
    def initialize(self):
        """Initialize component state before simulation."""
        pass

    @abstractmethod
    def update(self, time: float, dt: float):
        """
        Update component state for one time step.

        Args:
            time: Current simulation time
            dt: Time step size
        """
        pass

    @abstractmethod
    def get_results(self) -> Dict[str, Any]:
        """Get component results after simulation."""
        pass


@dataclass
class NoiseModel:
    """Models various noise sources in imaging systems."""

    # Quantum noise (Poisson)
    enable_quantum_noise: bool = True

    # Electronic noise (Gaussian)
    enable_electronic_noise: bool = True
    electronic_noise_std: float = 10.0  # ADC units

    # Structured noise patterns
    enable_structured_noise: bool = False

    def add_poisson_noise(self, signal: np.ndarray,
                          gain: float = 1.0) -> np.ndarray:
        """
        Add Poisson (quantum) noise to signal.

        Args:
            signal: Input signal (photon counts or proportional)
            gain: Conversion gain

        Returns:
            Noisy signal
        """
        if not self.enable_quantum_noise:
            return signal

        # Scale to photon counts
        counts = signal / gain
        counts = np.maximum(counts, 0)

        # Poisson sampling
        noisy_counts = np.random.poisson(counts)

        return noisy_counts * gain

    def add_gaussian_noise(self, signal: np.ndarray) -> np.ndarray:
        """
        Add Gaussian (electronic) noise to signal.

        Args:
            signal: Input signal

        Returns:
            Noisy signal
        """
        if not self.enable_electronic_noise:
            return signal

        noise = np.random.normal(0, self.electronic_noise_std, signal.shape)
        return signal + noise

    def apply_all(self, signal: np.ndarray, gain: float = 1.0) -> np.ndarray:
        """Apply all enabled noise models."""
        result = signal.copy()

        if self.enable_quantum_noise:
            result = self.add_poisson_noise(result, gain)

        if self.enable_electronic_noise:
            result = self.add_gaussian_noise(result)

        return result


class DetectorModel:
    """Generic detector model for imaging systems."""

    def __init__(self, n_elements: int, element_size: float,
                 efficiency: float = 0.9):
        """
        Initialize detector model.

        Args:
            n_elements: Number of detector elements
            element_size: Element size in mm
            efficiency: Detection efficiency (0-1)
        """
        self.n_elements = n_elements
        self.element_size = element_size
        self.efficiency = efficiency
        self.noise_model = NoiseModel()

        # Detector response
        self._signal = np.zeros(n_elements)
        self._counts = np.zeros(n_elements, dtype=int)

    def reset(self):
        """Reset detector state."""
        self._signal.fill(0)
        self._counts.fill(0)

    def detect(self, incident_flux: np.ndarray) -> np.ndarray:
        """
        Simulate detection of incident radiation.

        Args:
            incident_flux: Incident flux per element

        Returns:
            Detected signal with noise
        """
        # Apply detection efficiency
        detected = incident_flux * self.efficiency

        # Add noise
        detected = self.noise_model.apply_all(detected)

        self._signal += detected
        self._counts += 1

        return detected

    @property
    def signal(self) -> np.ndarray:
        """Get accumulated signal."""
        return self._signal

    @property
    def counts(self) -> np.ndarray:
        """Get detection event counts."""
        return self._counts
