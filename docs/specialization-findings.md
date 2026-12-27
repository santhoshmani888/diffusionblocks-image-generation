# When the full DiT overtook the noise specialists

*CIFAR-10 · Exploratory checkpoint study*

Which model should denoise a given input? In this [DiffusionBlocks](https://arxiv.org/abs/2506.14202) reproduction, the answer depends on which models are available. Among the three four-layer specialists, the one trained for the input’s noise region had the lowest mean weighted EDM loss in all nine comparisons. When a 12-layer model trained across the full noise range joined the comparison, it won all three regions at checkpoints 60 and 100. The assigned specialists won all three at checkpoint 10.

## How the ranking changed

Gain is 100 × (1 − assigned specialist loss / baseline loss), using the ratio of means. A positive value favors the specialist. Changes are differences in percentage points (pp) with paired 95% bootstrap intervals.

| Noise region | Checkpoint 10 | Checkpoint 60 | Checkpoint 100 | Change from 10 to 100 (pp) |
|---|---:|---:|---:|---:|
| High | +1.14% | −0.33% | −0.48% | −1.62 [−1.96, −1.29] |
| Middle | +0.64% | −0.97% | −1.30% | −1.94 [−2.12, −1.75] |
| Low | +3.36% | −0.69% | −1.10% | −4.46 [−4.57, −4.35] |

The largest change occurred at low noise. The low-noise specialist improved from 0.2841 to 0.2466, a 13.19% reduction in loss. The full model improved from 0.2940 to 0.2440, a 17.02% reduction. All 12 model–region combinations improved between the first and final measurements. Three snapshots locate the reversal between the first two measurements but cannot identify the exact step or establish a smooth trajectory.

## Why the middle specialist lost much of its lead

The middle specialist’s margin over the best other specialist fell from 22.68% to 7.68%. The paired change was −15.00 pp [−15.41, −14.57]. On middle-noise inputs, the high-noise specialist remained the closest competitor throughout. Its loss fell 28.47%, while the middle specialist’s loss fell 14.60%. The low-noise specialist also improved 28.94% on these inputs.

The low-noise region illustrates a different pattern. Its assigned specialist widened its lead over the next specialist by 3.21 pp [2.80, 3.59] while losing ground to the full model. A strong preference for routing to one specialist therefore does not establish an advantage over a generalist.

## Evaluation and limits

The evaluation protocol uses 1,024 CIFAR-10 test images, five noise seeds and three nominal noise regions. Within each region and seed, every checkpoint and predictor sees the same images, labels, noise levels and Gaussian perturbations. The analysis averages repeated draws for each image and resamples image IDs jointly across checkpoints in 2,000 bootstrap replicates. The best competing specialist is reselected within each replicate.

Intervals are pointwise and conditional on the saved models and evaluation draws. The expanded sample overlaps the pilot. Independent training runs are needed to assess reproducibility across initializations. Checkpoint labels do not establish equal wall time or exact training FLOPs. These comparisons concern single-step denoising. They do not measure FID or isolate the effects of model depth, training exposure or parameter sharing.

## Next control

Train a single four-layer denoiser over the full noise range. Compare its loss with each specialist on the same inputs at equal per-network update counts. Also compare it at the three specialists’ combined update count to examine the effect of aggregate training cost. Report measured compute, examples seen and stored parameters separately. This control tests whether routing adds value at fixed active depth. Replicating the original comparison with independent training seeds addresses a separate question about the stability of the reversal.
