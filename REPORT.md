# Research Report — DiffusionBlocks on CIFAR-10

**Question:** can independently trained, noise-specific 4-layer DiTs preserve generation quality while reducing the memory and inference cost of a 12-layer DiT? We reproduced the efficiency gains, **but not the paper's FID advantage**.

## 1. What did we implement?

- **B=1:** one class-conditional DiT-S/2, 12 transformer layers, width 384, 6 heads, 2×2 patches, 32×32 RGB outputs (**32.48M parameters**).
- **B=3:** three **independent** 4-layer DiT denoisers (**33.59M parameters total**); train or run only one at a given noise level. These are alternatives, not three sequential stages.
- **EDM:** sigma range [0.002, 80], truncated log-normal noise (`Pmean = -1.2`, `Pstd = 1.2`), EDM preconditioning and weighted denoising loss (`sigma_data = 0.5`); 10% class-label dropout for classifier-free guidance.
- **Regions:** equi-probability noise boundaries at approximately 0.17963 and 0.50504. Each region is expanded at training time using overlap `gamma = 0.05`.
- **Inference:** 50 Euler updates, CFG scale 2.0, two denoiser calls per update. Our primary comparison uses **the same Karras schedule for B=1 and B=3**.

## 2. Was training matched, and did quality reproduce?

Both ran on an Apple M4 Pro (24 GB unified RAM), with effective batch size **512** (32 × 16 gradient accumulation), AdamW learning rate **1e-4**, no weight decay, and seed **42**. B=1 received **9,766 updates**, and B=3 received **29,298 updates (9,766 per specialist)**. Each denoiser therefore saw about 100 effective dataset passes; the total depth-updates are comparable because B=3 updates only four layers per step. Block updates used a shuffled balanced 3-step cycle rather than the paper's uniform random block selection.

| CIFAR-10 test Clean-FID ↓ | Paper (50k) | Ours (50k) |
|---|---:|---:|
| B=1 | 39.83 | **33.010** |
| B=3 | **37.20** | **36.873** |
| Difference (B=3 − B=1) | **−2.63** | **+3.863** |

Our **baseline is better**, contrary to the paper's ranking. Both final scores use 50,000 class-balanced RGB samples, 100 effective epochs, 50-step Euler, CFG 2, Karras, and one nominal generation seed each (the initial Gaussian draws were not explicitly paired across architectures). The paper uses the **minimum of three** evaluations; we did not reproduce that repetition or measure a 50k FID variance.

**Training reference.** Scoring the existing 50,000 baseline images against CIFAR-10 training statistics yielded Clean-FID 31.250823. The previously reported B=3 score was 35.243, a difference of about 3.992 points in favour of B=1. The paper used ADM statistics for train FID, so we keep this comparison separate. The test scores and B=3 train score are historical measurements. Only B=1 train was scored in this follow-up.

**Sampling sensitivity.** At 60 epochs, B=3 test Clean-FID on 2k samples was **63.899 with Karras** and **70.506 with the quantile schedule**; the B=1 scores were **58.141** and **60.184**. At 100 epochs, B=3 2k scores were **49.495 (Karras)** and **57.280 (quantile)**. This makes noise discretization an important implementation choice. The paper's Appendix H describes nearly even step allocation across blocks but the exact CIFAR-10 image-generation sampler is not released. We used common Karras for the headline comparison to control this variable. **2k diagnostic FIDs must not be directly compared to 50k FIDs.**

## 3. How much compute and memory did B=3 save?

| Measured / estimated quantity | B=1 | B=3 | Ratio |
|---|---:|---:|---:|
| Peak **tensor** allocation, MPS, microbatch 32 | 4,189.8 MiB | 1,702.3 MiB | **2.46× lower** |
| Sampling throughput, MPS, batch 32 | 2.669 images/s | 7.529 images/s | **2.82× faster** |
| Dominant-operation FLOPs per image | 1.211 TFLOPs | 0.404 TFLOPs | **2.997× lower** |

FLOPs count convolutions, linear layers and attention matrix multiplications at **2 FLOPs/MAC**. For CFG 2 and 50 steps, each image requires **100 denoiser calls**. The numbers exclude normalization, nonlinearities, EDM/CFG/Euler pointwise operations, encoding and FID extraction; they are **architecture counts**, not GPU hardware measurements. Peak tensor allocation is **not total device or system memory**. Script and detailed assumptions: `tests/profile_flops.py`, `flops_measurement/FLOPS_METHOD.md`.

## 4. Why are the measured gains not exactly 3×, and what remains uncertain?

The depth goes from 12 layers per denoiser call to four, so the main matrix computations fall by almost 3×. Actual latency also pays for patch/class/time embeddings, kernel dispatch, memory traffic, CFG bookkeeping and Euler updates. Peak memory includes parameters, optimizer buffers and other tensors as well as layer activations. B=3 stores three separate small networks, although only one is active during a training step.

The **FID ranking did not reproduce**. We cannot isolate the reason: the authors' image-generation code is unavailable, the baseline is unusually strong relative to the published baseline, the sampling discretization matters, and we have only one 50k evaluation per model. These are limitations, not evidence of a specific bug or a causal explanation.

## Testing specialization

We evaluated all three specialists and B=1 on the **same 1,024 held-out test images per sigma region**, with matched sigma and Gaussian noise realizations. Metric: weighted EDM denoising loss (lower is better).

| Denoiser | High sigma | Middle sigma | Low sigma |
|---|---:|---:|---:|
| **B=1 full DiT** | **0.196460** | **0.129375** | **0.247807** |
| High-noise specialist | 0.197040 | 0.142357 | 0.565697 |
| Middle-noise specialist | 0.394760 | 0.131122 | 0.380816 |
| Low-noise specialist | 0.657476 | 0.146202 | 0.250508 |

Each specialist is best **among specialists** in its own region (**3/3 diagonal matches**). But B=1 has slightly lower loss in every region: its advantage over the assigned specialist is about **0.30%, 1.35%, 1.09%** in high, middle and low noise. The off-diagonal evaluations largely test noise levels outside each specialist's usual training distribution. This confirms region-specific behavior, **not superiority over B=1 or a causal reason for FID**. This is one deterministic evaluation, with no repeated-noise confidence intervals.

## Evaluation reproducibility

The original 50,000 baseline samples were rescored against
both CIFAR-10 reference splits using a dedicated CPU
Clean-FID environment.

| Reference split | Clean-FID |
|---|---:|
| Train | 31.250823 |
| Test | 33.009786 |

The recomputed test score agrees with the historical
measurement of 33.010 to three decimal places.

This verifies the scoring pipeline on the existing samples.
Independent training and generation runs remain future work.

- [Training reference evaluation](results/fid/baseline_train.json)
- [Test reference evaluation](results/fid/baseline_test.json)
