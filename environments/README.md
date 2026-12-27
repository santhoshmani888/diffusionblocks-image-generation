# Tested environments

## Apple Silicon

| Component | Version |
|---|---|
| Hardware | Apple M4 Pro |
| Unified memory | 24 GB |
| Architecture | arm64 |
| Python | 3.12.16 |
| PyTorch | 2.16.0 |
| Torchvision | 0.29.2 |
| NumPy | 2.5.5 |
| SciPy | 1.16.3 |
| Accelerator | MPS |

## Installation

```bash
conda create -n diffusionblocks python=3.12 pip -y
conda activate diffusionblocks
python -m pip install -r environments/macos-arm64-py312.txt
python -m pip install --no-deps -e .
python -m pip check
```

## Validation

The following checks passed on the environment above.
- MPS tensor computation
- EDM preconditioning
- Noise distribution sampling
- Classifier-free guidance
- Euler integration
- DiffusionBlocks architecture
- Specialist routing
- Sampling schedule comparison
- Checkpoint metadata at 10, 60 and 100 epochs
- Forward inference using both final checkpoints

## Scope

This environment records successful local validation.
A fresh-environment installation and full training reproduction
remain to be verified.

The original training environment may differ from this
validation environment. CUDA validation is pending.

Model checkpoints are excluded from version control.
