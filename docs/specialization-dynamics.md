# How does specialization change during training?

The earliest saved checkpoint can establish that a preference is already visible.
It cannot date its onset. Epoch names are approximate. Check the recorded step
counts and training configuration before comparing training budgets.

Run from the repository root with the editable package installed and the directory
containing all six checkpoint files in DBLOCKS_CKPT_DIR. Choose a fresh output folder.

```bash
python -m dblocks.dynamics --root "$DBLOCKS_CKPT_DIR" --out outputs/dynamics
python -m pip install matplotlib  # optional plots
python -m dblocks.dynamics --out outputs/dynamics --plot-only
```

For a smoke test append `--images 128 --seeds 11` to the evaluation command and
use a different output directory. The default uses 1,024 CIFAR-10 test images,
five noise seeds and batches of 32. The test split may download on first run.
It bypasses the shuffled loader, drawing a fixed subset without replacement.
Each region uses the nominal truncated log-normal distribution. Within a region
and seed all models and checkpoints receive the same image, class, sigma and
Gaussian noise. The manifest stores checkpoint and input fingerprints. This
protocol changes the image and noise draws from the historical pilot.

The local losses.npz array named losses is indexed by checkpoint, seed, region,
image and predictor (baseline, high, mid, low). The default training loss still
returns a scalar. Summary columns use means over images and seeds. Positive gain
means lower assigned loss than the baseline, as in the original evaluator.
Positive margin means lower loss than the best other specialist. Each is
100 times one minus the ratio of the assigned mean to its comparator mean.
A larger margin can reflect worse alternatives. Inspect the absolute losses too.

Changes are late minus early in percentage points. Percentile intervals use
2,000 paired bootstrap replicates over image IDs after averaging seeds, reselecting
the best alternative within each replicate. They are pointwise and conditional on
these checkpoints and noise draws. They do not measure training-run variation.
The low-noise comparison was selected after seeing pilot results and is exploratory.
These tests measure denoising, not FID. Keep raw outputs local.

## Rebuilding the six checkpoints

The two full training commands in the README keep only the latest weights.
For the longitudinal study, train in segments and keep each segment under a
different name. The table gives the absolute step targets from the training
logs. Labels are approximate passes per denoiser at effective batch 512.

| Label | Baseline steps | Total specialist steps | Updates per specialist |
|---|---:|---:|---:|
| 10 | 1,000 | 3,000 | 1,000 |
| 60 | 5,860 | 17,580 | 5,860 |
| 100 | 9,766 | 29,298 | 9,766 |

Use a fresh output directory. This Bash recipe starts full training. It is
unnecessary for inspecting the published tables or using existing checkpoints.

```bash
(
  set -eu
  root=runs/dynamics-checkpoints
  mkdir -p runs
  mkdir "$root"
  for mode in baseline blocks; do
    factor=1
    if [ "$mode" = blocks ]; then factor=3; fi
    resume=()
    for epoch in 10 60 100; do
      case "$epoch" in
        10) updates=1000 ;;
        60) updates=5860 ;;
        100) updates=9766 ;;
      esac
      target="$root/${mode}_${epoch}epochs.pt"
      python -m dblocks.train --mode "$mode" --max-steps "$((updates * factor))" \
        --batch-size 32 --grad-accum-steps 16 --lr 1e-4 --seed 42 \
        --block-schedule balanced --checkpoint "$target" "${resume[@]}"
      resume=(--resume "$target")
    done
  done
)
export DBLOCKS_CKPT_DIR=runs/dynamics-checkpoints
```

The published summary and change tables support arithmetic checks and plotting.
Recomputing bootstrap intervals requires the per-image losses. Those arrays and
checkpoint weights remain external. A new evaluation produces its own manifest.
