# Does the first Euler step explain the quantile penalty?

The 100-epoch B=3 diagnostic Clean-FID was 49.495 with Karras and 57.280 with quantiles (2,000 images each). Step allocation and spacing both changed. This exploratory plan uses fixed trained checkpoints. No new generation results are claimed.

## Paired protocol

1. Recover both original checkpoints, record SHA-256, model settings, environment and preprocessing. Do not substitute freshly trained weights without labeling the run separately.
2. Generate a shared bank of initial standard Gaussian tensors on CPU from seeds 11, 23 and 47, pairing the same class and example index in all conditions. Pass explicit initial tensors to the sampler after moving to the target device. Save hashes and verify identical starting states. Export currently seeds before constructing the model, so a common CLI seed alone does not prove pairing.
3. Within each architecture compare Karras, quantile and a modified quantile grid. Keep 50 positive sigmas, terminal zero, Euler, CFG 2, batch size and checkpoint fixed. For the modified grid replace only index 1 (3.51) by Karras index 1 (71.50). Assert descending order, identical later nodes and the same 17/16/17 allocation as quantile. This redistributes the first two intervals. It moves the large jump one step later, so it tests first-step placement only.
4. First use 200 balanced examples to check routing, numerical stability and output hashes. For the diagnostic use 2,000 balanced examples per seed and condition. Report all paired Clean-FID differences (modified minus original quantile) and the mean per architecture. Negative favors modification. Compare the two architectures' deltas to assess whether the effect also appears without routing. Do not select the best seed. Three generation seeds cannot quantify training variance.
5. If signs are inconsistent, report instability. If both models move similarly, investigate discretization before attributing the effect to specialization. If only B=3 responds, inspect denoiser disagreement on identical states near handoffs as a follow-up. Confirm any headline comparison with 50k images and independent training seeds as budget permits. Keep 2k diagnostics separate.

## A second control

Train a single four-layer DiT over the full noise distribution. Compare to B=3 at the same active depth and total number of optimizer updates. Report total stored parameters, examples seen and actual time. This separates the value of access to multiple specialized networks from the speed gain of executing fewer layers. Total model capacity still differs.
