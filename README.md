# High-End Medical Imaging Systems

A comprehensive simulation and design framework for advanced medical imaging equipment including MRI, CT, PET/SPECT, and hybrid imaging systems.

## Overview

This project provides modular implementations for designing, simulating, and optimizing high-end medical imaging systems used in clinical diagnostics and research.

## System Categories

### MRI Scanners
- **Superconducting Magnet Design** - Cryogenic systems and magnet field optimization
- **Gradient Coil Optimization** - Electromagnetic simulation for gradient performance
- **RF Pulse Sequence Engineering** - Pulse sequence design and optimization
- **Quench Protection Systems** - Safety systems for superconducting magnets
- **Shim Coil Arrays** - Field homogeneity correction systems

### CT Scanners
- **X-ray Tube & Detector Arrays** - Source and detector design
- **Gantry Rotation Mechanics** - Sub-millisecond timing control systems
- **Iterative Reconstruction** - Advanced image reconstruction algorithms
- **Dose Optimization** - Patient dose minimization systems

### PET/SPECT Systems
- **Scintillator Crystal Arrays** - Detection material optimization
- **Photomultiplier/SiPM Detectors** - Photon detection systems
- **Coincidence Detection Electronics** - Timing and event processing
- **Attenuation Correction** - Image quantification algorithms

### Hybrid Systems
- **PET-MRI** - Integrated PET and MRI (magnetic interference mitigation)
- **PET-CT** - Combined PET and CT fusion systems
- **SPECT-CT** - Integrated SPECT and CT combinations

## Project Structure

```
High-End-Imaging-Systems/
├── mri/
│   ├── magnet/           # Superconducting magnet design
│   ├── gradient/         # Gradient coil systems
│   ├── rf_pulse/         # RF pulse sequences
│   ├── quench/           # Quench protection
│   └── shim/             # Shim coil arrays
├── ct/
│   ├── xray/             # X-ray tube and detectors
│   ├── gantry/           # Gantry mechanics
│   ├── reconstruction/   # Image reconstruction
│   └── dose/             # Dose optimization
├── pet_spect/
│   ├── scintillator/     # Crystal arrays
│   ├── detectors/        # PMT/SiPM systems
│   ├── coincidence/      # Coincidence detection
│   └── attenuation/      # Attenuation correction
├── hybrid/
│   ├── pet_mri/          # PET-MRI integration
│   ├── pet_ct/           # PET-CT fusion
│   └── spect_ct/         # SPECT-CT combination
└── common/
    ├── physics/          # Shared physics models
    ├── simulation/       # Simulation framework
    └── utils/            # Utility functions
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from mri.magnet import SuperconductingMagnet
from ct.reconstruction import IterativeReconstructor
from pet_spect.coincidence import CoincidenceProcessor

# Example: Configure an MRI magnet system
magnet = SuperconductingMagnet(field_strength=3.0, bore_diameter=0.7)
magnet.optimize_homogeneity()
```

## Requirements

- Python 3.9+
- NumPy, SciPy for numerical computations
- SimPy for discrete event simulation
- Matplotlib for visualization

## License

MIT License - See LICENSE file for details.
