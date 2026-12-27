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

## Clean-FID scoring on CPU

The training environment passed the model tests, but its torch build lacked
`torch.jit.load`, which Clean-FID 0.1.35 uses to load Inception. Run scoring
separately from training. The following pins are the scoring recipe. The
original historical evaluations may have used other versions.

```bash
conda create -n dblocks-fid python=3.12 pip -y
conda activate dblocks-fid
python -m pip install -r environments/cleanfid-py312.txt
python -m pip check
python scripts/score_fid.py --smoke
```

The smoke check loads the Inception extractor and may download weights.
Scoring also needs reference statistics. For either reference split, point the
script at an existing class-balanced 50k export with metadata.json. It uses
the same CPU protocol for both splits and saves package versions with the score.

```bash
python scripts/score_fid.py runs/baseline_50k --split train --out outputs/b1-train.json
python scripts/score_fid.py runs/baseline_50k --split test --out outputs/b1-test.json
```
