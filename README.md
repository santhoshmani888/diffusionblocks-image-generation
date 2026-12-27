# DiffusionBlocks on CIFAR-10

An independent PyTorch implementation of the CIFAR-10 image-generation experiment in [**DiffusionBlocks**](https://arxiv.org/pdf/2506.14202) by **Makoto Shing, Masanori Koyama and Takuya Akiba** (ICLR 2026). The comparison follows Table 2 of the paper.

[Paper (PDF)](https://arxiv.org/pdf/2506.14202) · [Official Sakana AI repository](https://github.com/SakanaAI/DiffusionBlocks) · [How to cite](#citation)

## Acknowledgements and scope

Shing, Koyama and Akiba introduced the DiffusionBlocks method. Thanks to the authors and Sakana AI for releasing the [official implementation](https://github.com/SakanaAI/DiffusionBlocks) under Apache-2.0. At the time of this study, their public release covered classification. This repository independently implements the image-generation experiment using class-conditional DiT-S/2 and EDM.

The experiments compare a 12-layer denoiser (B=1) with three independent four-layer specialists (B=3). The study includes training and sampling code, efficiency benchmarks, paired evaluation and an analysis of how noise specialization changes across three checkpoints.

On an Apple M4 Pro, the specialists sampled 2.82× faster and used 59.4% less peak training tensor memory. The full model achieved lower test Clean-FID (33.010 vs 36.873, one 50,000-image evaluation per model). The [checkpoint study](#research-extension--noise-specialization-over-training) examines how their denoising losses changed during training.

[Results and limitations](REPORT.md) · [Implementation decisions and AI assistance](DECISION_LOG.md)

## Check the saved evidence on CPU

Run `python3 audit.py` from this directory with Python 3.12. The script reads the saved specialization CSV and metric summary, reconstructs both noise schedules in scalar arithmetic, and reports the first Euler interval and region counts. Compare with [expected output](results/audit.txt). This checks reported arithmetic and routing, without rerunning training or FID.

Run `python3 scripts/check_release.py` to verify the local links and the arithmetic in both checkpoint tables.

The middle specialist receives just four of 50 Karras updates. Equalizing step counts also changes the first interval. See the [paired experiment plan](NEXT.md).

## Citation

Please cite the original paper when discussing the method. If you use this implementation, evaluation tools or experimental results, please also cite [this software](CITATION.cff) and identify the release or commit you used.

<details>
<summary>Original paper · BibTeX</summary>

```bibtex
@inproceedings{shing2026diffusionblocks,
  author    = {Shing, Makoto and Koyama, Masanori and Akiba, Takuya},
  title     = {{DiffusionBlocks}: Block-wise Neural Network Training via Diffusion Interpretation},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=pwVSmK71cS}
}
```

</details>

## How it works

```mermaid
flowchart TB
    X[Clean CIFAR-10 image and class] --> N[Sample noise level sigma; add Gaussian noise]
    N --> R{Training mode}
    R -->|B=1| F[One 12-layer DiT; update all 12 layers]
    R -->|B=3| S[Select high, middle, or low noise region]
    S --> H[High-noise 4-layer DiT]
    S --> M[Mid-noise 4-layer DiT]
    S --> L[Low-noise 4-layer DiT]
    F --> E[EDM-weighted denoising loss]
    H --> E
    M --> E
    L --> E
```

**The three specialists are not stacked in sequence.** Each is a separate EDM denoiser, with its own patch embedding, time/class conditioning, four transformer layers and output head. During training, one specialist receives an optimizer update; during sampling, only the specialist assigned to the current noise level runs.

```mermaid
flowchart LR
    Z[Gaussian image noise, sigma = 80] --> T[50 Euler steps]
    T --> C[Conditional and unconditional predictions; CFG = 2]
    C --> D{Current sigma}
    D -->|high| H[High specialist]
    D -->|middle| M[Middle specialist]
    D -->|low| L[Low specialist]
    H --> U[One Euler update]
    M --> U
    L --> U
    U --> T
    T --> O[RGB image, 32 by 32]
```

For **B=1**, replace the three specialists with one 12-layer DiT at every step. The sampler makes two denoiser calls per Euler step when CFG is 2.0 (100 calls per image). The code supports **Karras** and **quantile** sigma schedules; the matched final comparison uses **Karras for both models**.

## Setup

Python **3.12** was used in development. Install a PyTorch + torchvision pair compatible with your machine first, especially on NVIDIA CUDA (use the [official PyTorch selector](https://pytorch.org/get-started/locally/)). Then:

```bash
# From the repository root, with a virtual environment activated
python -m pip install -e '.[dev]'
python -c 'import torch; print("CUDA:", torch.cuda.is_available(), "MPS:", torch.backends.mps.is_available())'
```

The project uses `torch`, `torchvision`, `numpy`, `Pillow`, and `clean-fid`. We pin **SciPy 1.16.3** because the evaluated `clean-fid` version calls the older `scipy.linalg.sqrtm(..., disp=False)` API. Data are downloaded automatically to `data/` by torchvision on first use. `get_device()` selects CUDA, then MPS, then CPU. **All reported GPU benchmarks were measured on Apple M4 Pro MPS; CUDA execution remains to be verified on actual NVIDIA hardware.**

### Tests

Run from the repository root after installing the development dependencies.
The default suite uses synthetic inputs. It exercises the model and sampler without
downloading CIFAR-10, loading saved checkpoints or running the training CLI.

```bash
python -m pytest --collect-only -q
python -m pytest -q
```

Optional suites require additional resources. Integration tests may download CIFAR-10,
train short runs and compare resumed and uninterrupted optimizer states for both modes.
Export checks expect 20 PNGs and metadata in each of `runs/fid_smoke/baseline` and
`runs/fid_smoke/blocks`. Use the CUDA smoke check only on an NVIDIA machine.

```bash
python -m pytest -q -m integration
python -m pytest -q -m exports
python tests/smoke_cuda.py
```

## Reproducing the experiments

All commands are run from the repository root. `--max-steps` specifies the **absolute** optimizer step target; use `--resume` to continue a saved run. The effective batch is 32 microbatch images × 16 accumulation steps = **512**. The checkpoints and 50k PNG datasets are large and **not included in this source archive**.

```bash
mkdir -p runs logs

# 100 effective epochs, B=1 (9,766 full-model updates)
PYTHONPATH=src python -m dblocks.train \
  --mode baseline --max-steps 9766 --batch-size 32 \
  --grad-accum-steps 16 --lr 1e-4 --seed 42 \
  --checkpoint runs/baseline.pt --save-every 50 --log-every 100

# 100 effective epochs per specialist, B=3 (29,298 total updates)
PYTHONPATH=src python -m dblocks.train \
  --mode blocks --max-steps 29298 --batch-size 32 \
  --grad-accum-steps 16 --lr 1e-4 --seed 42 \
  --block-schedule balanced --checkpoint runs/blocks.pt \
  --save-every 150 --log-every 300
```

For example, to resume: use `--resume runs/baseline.pt` and the same training arguments, instead of `--checkpoint`. The resume logic restores optimizer and RNG states. Training schedules/seed and effective batch must match the checkpoint.

### Paired sampling

For new comparisons pass `--paired --schedule karras` to both exports.
The exporter assigns class `i % 10` to image index i and generates its standard
Gaussian input using a separate CPU generator keyed by protocol, seed and index.
The sampler scales the tensor by the first sigma exactly once. With the same
PyTorch build, changing the model or export batch size leaves these inputs fixed.
The ordered SHA-256 digest covers sample IDs, labels and unscaled float32 noise.
Equal input digests do not guarantee equal generated images or equal solver settings.

Check both 100-epoch checkpoints locally with
`python scripts/check_pairs.py "$DBLOCKS_CKPT_DIR"`.
This writes ten images per model to temporary directories using four Euler steps
and different batch sizes. It checks pairing only. It does not measure quality.

### Sample generation and Clean-FID

The historical results below used the original unpaired RNG path, which remains
the default. New paired evaluations should be reported separately.

```bash
# Change --mode and --checkpoint for B=3; use a fresh output directory.
PYTHONPATH=src python -m dblocks.export_samples \
  --mode baseline --checkpoint runs/baseline.pt \
  --output-dir runs/baseline_50k --num-images 50000 \
  --batch-size 32 --num-steps 50 --cfg-scale 2 \
  --schedule karras --seed 42

```

Score the exported images using the [separate CPU scoring environment](environments/README.md#clean-fid-scoring-on-cpu). The split selects the real reference statistics. Both commands use the same generated images.

```bash
python scripts/score_fid.py runs/baseline_50k --split train --out outputs/b1-train.json
python scripts/score_fid.py runs/baseline_50k --split test --out outputs/b1-test.json
```

Samples are 32×32 RGB PNGs, class-balanced (5,000 per class for 50k). The exporter writes `metadata.json` with checkpoint, step, sigma schedule, CFG and class counts. Use `--mode blocks --checkpoint runs/blocks.pt` for B=3. The `--schedule quantile` alternative was tested separately as an ablation, not used in the matched 50k comparison.

## Results at a glance

| Measure | B=1 | B=3 | Notes |
|---|---:|---:|---|
| **Test Clean-FID ↓ (50k, 100 epochs)** | **33.010** | **36.873** | Same 50-step Euler / CFG 2 / Karras protocol; one seed |
| Train Clean-FID ↓ (50k) | **31.251** | 35.243 | CIFAR-10 train reference, Clean-FID protocol |
| Parameters | 32.48M | 33.59M total | Only one 4-layer specialist runs at a time |
| Peak training tensor memory | 4,189.8 MiB | 1,702.3 MiB | MPS, 32-image **microbatch**, not effective batch 512 |
| Sampling throughput | 2.669 images/s | 7.529 images/s | MPS, batch 32, 50 steps, CFG 2 |
| Dominant-operation FLOPs/image | 1.211 T | 0.404 T | 2 FLOPs/MAC; excludes pointwise ops |

B=3's measured memory reduction is **2.46×**, sampling speedup **2.82×**, and estimated dominant-operation FLOP reduction **2.997×**. The difference from an exact 3× wall-clock or memory saving comes from embeddings, activations outside the transformer stack, memory movement, dispatch and other overhead. See [flops_measurement/FLOPS_METHOD.md](flops_measurement/FLOPS_METHOD.md) for what was counted.

## Qualitative samples

These grids are illustrative. Their original generation settings were not recorded alongside the images. For new comparisons, pass `--schedule karras --num-steps 50` explicitly to `dblocks.generate` for both modes. For paired inputs, use `dblocks.export_samples --paired`.

### Baseline B=1

![Baseline samples](assets/baseline_100ep.png)

### DiffusionBlocks B=3

![DiffusionBlocks samples](assets/blocks_100ep.png)

## Single-draw specialization check at checkpoint 100

This earlier run uses different image and noise draws from the checkpoint study below. We evaluated each specialist **in every sigma region**, plus the B=1 baseline, with the same 1,024 held-out CIFAR-10 test images and noise draws per region. Every specialist had the lowest loss **among the three specialists** in its assigned region (3/3 matches). B=1 nevertheless had slightly lower weighted EDM loss in all three regions. This shows regional specialization, **not** a causal explanation of better FID. Full matrix and caveats are in [REPORT.md](REPORT.md).

```bash
PYTHONPATH=src python tests/eval_specialization.py \
  --baseline runs/baseline.pt --blocks runs/blocks.pt \
  --num-images 1024 --batch-size 32 \
  --output-csv runs/specialization.csv
PYTHONPATH=src python tests/profile_flops.py --output runs/flops.json
```

## Repository map

- `src/dblocks/dit.py`, `edm.py`, `noise.py`: DiT, EDM objective/preconditioning, noise partitions
- `src/dblocks/blocks.py`, `sampler.py`: independent specialists, block routing, CFG and Euler sampling
- `src/dblocks/train.py`, `checkpoint.py`: training, gradient accumulation and resuming
- `src/dblocks/export_samples.py`, `generate.py`: FID PNG export and small sample grids
- `tests/`: functional tests, efficiency profiling and specialization experiment
- `runs/`: included **small** results/metadata only; model weights and generated images are excluded
- [REPORT.md](REPORT.md), [DECISION_LOG.md](DECISION_LOG.md): research findings, limitations, decisions and AI-use disclosure

## Research extension — Noise specialization over training

We evaluated a full 12-layer DiT and three independent four-layer
noise specialists at checkpoints 10, 60 and 100 using 1,024 held-out
CIFAR-10 images and five evaluation noise seeds.

![Specialization trajectories](results/specialization_dynamics/trajectory.png)

### Assigned specialist gain over the full DiT

Positive values indicate lower weighted EDM denoising loss.

| Noise region | Checkpoint 10 | Checkpoint 60 | Checkpoint 100 |
|---|---:|---:|---:|
| High | +1.14% | -0.33% | -0.48% |
| Middle | +0.64% | -0.97% | -1.30% |
| Low | +3.36% | -0.69% | -1.10% |

Each specialist remained the strongest specialist in its assigned
region across all nine checkpoint-region comparisons. However, the
full DiT achieved lower mean denoising loss across all three regions
at checkpoints 60 and 100.

The largest change occurred in the low-noise region, with a
4.46-percentage-point decline in relative specialist gain.

![Denoising loss matrices](results/specialization_dynamics/loss.png)

These exploratory results are conditional on the trained checkpoints.
Independent training seeds and additional architectural controls
remain future work.

- [Research findings](docs/specialization-findings.md)
- [Evaluation methodology](docs/specialization-dynamics.md)
- [Numerical results](results/specialization_dynamics/summary.csv)
- [Paired bootstrap changes](results/specialization_dynamics/changes.csv)

### Redraw the figures from the published CSV

```bash
python -m pip install -e '.[plots]'
python -m dblocks.dynamics --out results/specialization_dynamics --plot-summary
```

This redraws the stored estimates and intervals. See the [training and evaluation protocol](docs/specialization-dynamics.md) to rebuild the models and compute new estimates.
