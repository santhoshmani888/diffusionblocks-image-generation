# Decision Log

Short record of what we chose, why, and what the results did or did not establish.

| Decision | Reason / evidence | Limitation |
|---|---|---|
| Build B=1 and B=3 around the same DiT-S/2 / EDM interface | Makes training, sampling and denoising-loss comparisons straightforward. | Published image-generation implementation was unavailable; this is our implementation, not byte-for-byte parity. |
| Use independent 4-layer denoisers for B=3 | The paper's method trains blocks without a shared backpropagation chain. Each has its own embeddings, transformer layers and head. | Slightly more total parameters (33.59M vs 32.48M). |
| Partition truncated EDM noise by equal probability | Raw sigma intervals would put most training mass in one region; inverse-CDF boundaries yield ~0.17963 and 0.50504. | Gamma 0.05 expands ranges in log-sigma; specialists still see different distributions. |
| Use `gamma=0.05` | Paper setting intended to smooth transitions between regions. | Not separately ablated. |
| Balance block updates in shuffled 3-step cycles | Makes 9,766 updates per specialist exact and simplifies matched-budget accounting. | Paper describes random block selection; ours is a documented deviation. |
| Accumulate 16 microbatches of 32 | Fits 24 GB Mac memory while matching effective batch 512. | Memory measurements report a 32-image microbatch, not 512 simultaneous images. |
| Include optimizer and RNG states in checkpoints | Supports reliable resume for long runs. Verified resume behavior in tests. | Reproduction across unlike hardware/software stacks need not be bit-identical. |
| Use Karras sampling for the final common-schedule comparison | Released classification code uses Karras for baseline and quantile for blocks; the paper discusses equi-probable block use. We tested both: quantile produced worse diagnostic FID, so we held schedule fixed to compare models. | The paper's exact CIFAR-10 generation discretization was not released. Results for Karras should not be presented as an exact published inference recipe. |
| Limit formal FID to one 50k seed per model | Enough to establish a matched, large-sample comparison within the available compute. | Paper reports the minimum of three runs; no measured 50k variance here. |
| Keep train FID separate from paper's ADM metric | Our train evaluation uses Clean-FID reference statistics, which are not ADM statistics. | B=1 train Clean-FID 31.251, B=3 35.243. The B=1 follow-up reused the original 50k export with a separate TorchScript-compatible CPU environment. |
| Test specialization | No extra training; directly tests what the independent denoisers have learned. | The 3/3 diagonal does not imply B=3 has better loss than B=1 or explain FID causally. |
| Stop after the 100-epoch matched comparison | Completed the paper's stated epoch budget and the efficiency measurements. | Published quality ranking was not reproduced; no further hyperparameter search. |

## Debugging and checks worth retaining

- **CDF boundaries:** used truncated log-normal inverse CDF, descending high → middle → low routing, and endpoint clamping to avoid floating-point boundary errors.
- **Gradient isolation:** confirmed only the selected B=3 denoiser receives gradients and optimizer updates; also tested accumulation and checkpoint resume.
- **FID sample export:** saved balanced 32×32 RGB PNGs, explicit checkpoint/sampler metadata and separate output directories to avoid accidental sample mixing.
- **Clean-FID / SciPy:** pinned SciPy 1.16.3 after a `sqrtm(..., disp=False)` compatibility error; did not change existing generated samples.
- **FLOPs:** used model-aware hooks including MultiheadAttention projections and attention matmuls, checked CFG call counts, and reported excluded operations rather than labeling the result hardware FLOPs.

## AI assistance and authorship

- **Paper:** AI helped interpret the EDM derivation, equi-probability partitioning and its relationship to diffusion / flow matching. I reviewed the mathematics and chose the experimental questions.
- **Code:** AI helped draft and revise component-level PyTorch implementations (DiT-S/2, EDM, sampling, blocks, tests, checkpointing and profiling). I executed the tests, inspected results, corrected issues and ran the full experiments.
- **Writing:** AI helped scaffold and edit the README, research report and ablation write-up against my experiment outline. I selected the claims and retained negative results and limitations.
