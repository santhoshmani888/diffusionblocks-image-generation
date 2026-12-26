# FLOPs per generated CIFAR-10 image: DiffusionBlocks reproduction

## Reproduce

Place `profile_flops.py` at `tests/profile_flops.py` in the **existing** project (next to `tests/profile_training.py`). Run from the project root:

```bash
PYTHONPATH=src python tests/profile_flops.py --output runs/flops_50step_cfg2.json
```

The script uses CPU by default, so it can run while CUDA/MPS is busy. It uses **the existing** `dblocks.dit`, `dblocks.edm`, `dblocks.blocks`, and `dblocks.sampler` modules, instantiates the exact architectures, and does **not** need checkpoints or load model weights. It checks parameter counts against the trained architectures before proceeding.

## Results (verified with the provided source code)

| Quantity | B=1 baseline | B=3, one specialist per step |
|---|---:|---:|
| DiT transformer layers per network forward | 12 | 4 |
| All parameters stored | 32,475,660 | 33,587,748 |
| Dominant-operator FLOPs / denoiser call | 12.106629 GFLOPs | 4.039410 GFLOPs |
| Denoiser calls / generated image | 100 | 100 |
| **Dominant-operator FLOPs / generated image** | **1.210663 TFLOPs** | **0.403941 TFLOPs** |
| Reduction (B=1 divided by B=3) | — | **2.9971x** |

Sampling uses 50 Euler steps, and CFG scale 2.0 triggers a conditional and unconditional **separate** forward pass for each Euler step. Each B=3 call selects exactly one 4-layer specialist; it does not execute all three.

The script also validates actual sampler invocation counts using a lightweight stand-in denoiser, and reports the block routing counts under Karras (33/4/13) and quantile (17/16/17) sigma discretizations. Both schedules have the same **total FLOPs** here because each specialist is architecturally identical and only one is active at a time.

## FLOP methodology and limitations

This is a deterministic **architecture-aware dominant-operation count**, not elapsed time, energy measurement, or hardware performance-counter reading. The script attaches hooks to real `Conv2d`, `Linear`, and `MultiheadAttention` forward executions. Because `nn.MultiheadAttention(..., need_weights=False)` can fuse the attention computations and use functional projections (which generic `nn.Linear` hooks or profiler summaries may miss), the hook explicitly includes all four dense projections and both QKᵀ and attention-weighted-value matrix multiplications.

* Convention: **2 FLOPs per multiply-accumulate**, equivalent to one multiplication and one addition. GFLOPs/TFLOPs use decimal 10^9/10^12.
* Included: patch projection, time embedding MLP, all transformer MLP and modulation projections, attention Q/K/V/out projections, QKᵀ and AV matmuls, and output projection.
* Excluded: bias addition, elementwise activations (GELU, SiLU), LayerNorm, attention softmax, EDM preconditioning scalar/elementwise operations, CFG blending arithmetic, Euler integration pointwise operations, image quantization/PNG encoding and Clean-FID features. These make the reported count a **slight undercount** of every arithmetic operation, but have much smaller complexity than the included matrix multiplications.
* A one-image CPU forward is performed per architecture to exercise the real modules. The one-call arithmetic is multiplied by the exact number of denoiser calls from the existing sampler. The expensive full 50-step neural sampler is **not** run for FLOP counting.
* `profile_flops.py` checks the stored parameter totals of the intended CIFAR-10 architectures to flag accidental configuration drift.

## Research report wording

> We used forward-hook instrumentation of the implemented DiT and an explicit multiply-add convention (2 FLOPs/MAC) to count dense linear, convolution and attention matrix-multiplication operations, including the fused multi-head attention computations. At 32 × 32 resolution, the 12-layer baseline required approximately 12.107 GFLOPs per denoiser evaluation and a 4-layer DiffusionBlocks specialist required 4.039 GFLOPs. For 50-step Euler sampling with CFG scale 2.0, the sampler executes 100 denoiser evaluations per image, giving approximately **1.211 TFLOPs/image** for B=1 and **0.404 TFLOPs/image** for B=3, a **2.997×** reduction in counted operations. This metric excludes lower-cost elementwise and normalization operations and does not represent a hardware-counter measurement. The measured MPS inference speedup at batch size 32 was **2.82×**, smaller than the FLOP ratio because wall-clock execution includes kernel-launch, memory and non-matrix-arithmetic overheads.
