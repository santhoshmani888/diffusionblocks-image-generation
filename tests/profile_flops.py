"""Architecture-aware dominant-operation FLOP accounting for CIFAR-10 DiT/EDM.

Run from project root:
  PYTHONPATH=src python tests/profile_flops.py --output runs/flops_50step_cfg2.json

Counts 2 FLOPs per multiply-add in conv/linear and both attention matmuls.
PyTorch MHA's fused attention/projection ops are accounted for explicitly.
Excludes bias additions, nonlinearities, normalization, softmax, elementwise
EDM preconditioning/CFG/Euler and PNG/FID operations. No checkpoint needed.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch import nn

from dblocks.blocks import DiffusionBlocks, DiffusionBlocksSamplingAdapter
from dblocks.dit import DiT
from dblocks.edm import EDMPreconditioner
from dblocks.sampler import get_edm_sigmas, sample_edm


def measure_one_forward(denoiser, device):
    """Instrument one *actual* EDM denoiser forward, one image, CFG branch."""
    totals = Counter()
    handles = []
    # MHA uses functional projections internally, bypassing hooks on out_proj.
    # Exclude that child Linear and count all Q/K/V/output projections here.
    mha_out_proj_ids = {
        id(mod.out_proj)
        for mod in denoiser.modules()
        if isinstance(mod, nn.MultiheadAttention)
    }

    def linear_hook(name):
        def callback(module, inputs, output):
            if not isinstance(output, torch.Tensor):
                raise RuntimeError(f"Unexpected Linear output at {name}")
            totals["linear"] += 2 * output.numel() * module.in_features
        return callback

    def conv_hook(name):
        def callback(module, inputs, output):
            kh, kw = module.kernel_size
            kernel_volume = (module.in_channels // module.groups) * kh * kw
            totals["conv2d"] += 2 * output.numel() * kernel_volume
        return callback

    def mha_hook(name):
        def callback(module, inputs, output):
            query, key, value = inputs[:3]
            if not module.batch_first:
                raise ValueError("Expected batch_first=True")
            b, nq, d = query.shape
            bk, nk, kd = key.shape
            if (bk, kd) != (b, d) or value.shape != key.shape:
                raise ValueError("Expected self-attention with same embedding")
            if not (module.kdim == d and module.vdim == d and module.embed_dim == d):
                raise ValueError("Expected full-width Q, K and V")
            # 3 input projections (QKV), 1 output projection.
            totals["mha_projections"] += 2 * b * (3 * nq * d * d + nq * d * d)
            # Attention score (QK^T) and weighted values (AV).
            totals["mha_qk_av"] += 2 * b * (nq * nk * d + nq * nk * d)
        return callback

    for name, module in denoiser.named_modules():
        if isinstance(module, nn.MultiheadAttention):
            handles.append(module.register_forward_hook(mha_hook(name)))
        elif isinstance(module, nn.Linear):
            if id(module) not in mha_out_proj_ids:
                handles.append(module.register_forward_hook(linear_hook(name)))
        elif isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(conv_hook(name)))

    try:
        denoiser = denoiser.to(device).eval()
        # Only one forward! Do not execute a 50-step model on CPU.
        with torch.inference_mode():
            image = torch.zeros((1, 3, 32, 32), device=device)
            sigma = torch.tensor([1.0], device=device)
            labels = torch.tensor([0], device=device, dtype=torch.long)
            out = denoiser(image, sigma, labels)
            if out.shape != image.shape:
                raise RuntimeError(f"Unexpected denoiser output shape: {out.shape}")
    finally:
        for handle in handles:
            handle.remove()

    if not totals["mha_qk_av"] or not totals["conv2d"] or not totals["linear"]:
        raise RuntimeError(f"Missing expected operators in FLOP hooks: {totals}")
    return dict(totals)


class CountingDenoiser(nn.Module):
    """Cheap stand-in to validate the actual sampler's model-call count."""
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, z, sigma, labels):
        self.calls += 1
        return z


def validate_sampler_calls(num_steps, cfg_scale, schedule):
    model = CountingDenoiser()
    torch.manual_seed(7)
    with torch.inference_mode():
        out = sample_edm(
            model,
            labels=torch.tensor([0], dtype=torch.long),
            num_steps=num_steps,
            cfg_scale=cfg_scale,
            schedule=schedule,
        )
    if out.shape != (1, 3, 32, 32):
        raise RuntimeError("Sampler output shape mismatch")
    expected = num_steps * (2 if cfg_scale not in (0.0, 1.0) else 1)
    if model.calls != expected:
        raise RuntimeError(f"Sampler called model {model.calls} times, expected {expected}")
    return model.calls


def count_region_steps(blocks, num_steps, schedule):
    sigmas = get_edm_sigmas(num_steps=num_steps, schedule=schedule, device="cpu")
    counts = [0] * blocks.num_blocks
    # Last sigma is terminal zero; only positive sigma inputs call a model.
    for sigma in sigmas[:-1]:
        counts[blocks.select_block(float(sigma.item()))] += 1
    if sum(counts) != num_steps:
        raise RuntimeError("Block routing accounting mismatch")
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-steps", type=int, default=50)
    p.add_argument("--cfg-scale", type=float, default=2.0)
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--output", default="runs/flops_50step_cfg2.json")
    args = p.parse_args()
    if args.num_steps < 2:
        p.error("num-steps must be at least 2")

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device(args.device)

    baseline = EDMPreconditioner(DiT()).eval()
    blocks = DiffusionBlocks(num_blocks=3, total_depth=12, gamma=0.05).eval()
    # All experts use the identical architecture; forward the first expert.
    expert = blocks.denoisers[0].eval()

    # Verify the expected model sizes so the result cannot silently count
    # a different DiT configuration from the experimental checkpoints.
    base_params = sum(p.numel() for p in baseline.parameters())
    block_params = sum(p.numel() for p in blocks.parameters())
    if (base_params, block_params) != (32_475_660, 33_587_748):
        raise RuntimeError(
            f"Unexpected parameter counts: baseline={base_params}, blocks={block_params}"
        )

    baseline_counts = measure_one_forward(baseline, device)
    expert_counts = measure_one_forward(expert, device)

    # Ensure experts all share architecture (but NOT weights).
    expert_shapes = [
        [(name, tuple(param.shape)) for name, param in model.named_parameters()]
        for model in blocks.denoisers
    ]
    if not all(shapes == expert_shapes[0] for shapes in expert_shapes):
        raise RuntimeError("Block architectures differ; need per-block profiling")

    sampler_calls = {}
    routed_steps = {}
    for schedule in ("karras", "quantile"):
        sampler_calls[schedule] = validate_sampler_calls(
            args.num_steps, args.cfg_scale, schedule
        )
        routed_steps[schedule] = count_region_steps(blocks, args.num_steps, schedule)

    num_calls = sampler_calls["karras"]
    base_total = sum(baseline_counts.values()) * num_calls
    block_total = sum(expert_counts.values()) * num_calls
    # Each timestep uses exactly ONE expert, not three.
    ratio = base_total / block_total

    result = {
        "metric": "dominant_operator_flops",
        "flop_definition": "2 FLOPs/MAC; Linear, Conv2d, attention QK^T and AV",
        "excluded": [
            "bias additions", "LayerNorm", "GELU/SiLU", "softmax",
            "EDM preconditioning pointwise ops", "CFG arithmetic",
            "Euler integration pointwise ops", "PNG encoding", "FID extraction",
        ],
        "image_size": [3, 32, 32],
        "cfg_scale": args.cfg_scale,
        "num_euler_steps": args.num_steps,
        "denoiser_calls_per_image": num_calls,
        "baseline_parameters": sum(p.numel() for p in baseline.parameters()),
        "blocks_parameters_total": sum(p.numel() for p in blocks.parameters()),
        "per_denoiser_forward_flops": {
            "baseline": sum(baseline_counts.values()),
            "block": sum(expert_counts.values()),
        },
        "per_denoiser_forward_breakdown": {
            "baseline": baseline_counts,
            "block": expert_counts,
        },
        "per_image_flops": {"baseline": base_total, "blocks": block_total},
        "per_image_tflops": {
            "baseline": base_total / 1e12,
            "blocks": block_total / 1e12,
        },
        "ratio_baseline_over_blocks": ratio,
        "actual_sampler_calls_by_schedule": sampler_calls,
        "block_steps_by_schedule": routed_steps,
        "flop_device": str(device),
        "notes": "Architecture counts, not elapsed time or hardware FLOP counters. No checkpoints loaded.",
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")

    print("FLOP accounting: 2 FLOPs per multiply-add, no bias/pointwise operations")
    print(f"Baseline parameters: {result['baseline_parameters']:,}")
    print(f"B=3 total parameters: {result['blocks_parameters_total']:,}")
    print(f"Euler steps: {args.num_steps} | CFG: {args.cfg_scale} | denoiser calls/image: {num_calls}")
    print(f"Baseline forward: {sum(baseline_counts.values()) / 1e9:.6f} GFLOPs")
    print(f"One 4-layer specialist forward: {sum(expert_counts.values()) / 1e9:.6f} GFLOPs")
    print(f"Baseline image: {base_total / 1e12:.6f} TFLOPs")
    print(f"DiffusionBlocks image: {block_total / 1e12:.6f} TFLOPs")
    print(f"Dominant-operation FLOP reduction: {ratio:.4f}x")
    print(f"Karras routed steps (high/mid/low): {routed_steps['karras']}")
    print(f"Quantile routed steps (high/mid/low): {routed_steps['quantile']}")
    print(f"JSON saved: {out_path}")
    print("FLOP accounting: PASS")


if __name__ == "__main__":
    main()
