
import argparse

import torch

from dblocks.data import get_cifar10_loader
from dblocks.edm import edm_training_loss
from dblocks.export_samples import load_denoiser
from dblocks.noise import (
    equal_probability_boundaries,
    sample_truncated_lognormal,
)
from dblocks.train import get_device


@torch.inference_mode()
def main(args):
    torch.manual_seed(42)
    device = get_device()

    baseline, _, baseline_step = load_denoiser(
        "baseline",
        args.baseline,
        device,
    )

    block_adapter, _, blocks_step = load_denoiser(
        "blocks",
        args.blocks,
        device,
    )

    # The adapter owns our independently trained
    # DiffusionBlocks model.
    blocks = block_adapter.blocks

    loader = get_cifar10_loader(
        batch_size=args.batch_size,
        train=False,    # Held-out CIFAR-10 test set
        drop_last=True,
    )

    bounds = equal_probability_boundaries(3)
    intervals = list(zip(bounds[:-1], bounds[1:]))[::-1]

    print("Device:", device)
    print("Baseline checkpoint step:", baseline_step)
    print("Blocks checkpoint step:", blocks_step)
    print("Test images per region:", args.num_images)
    print()

    results = []

    for idx, (low, high) in enumerate(intervals):
        # Same deterministic noise distribution for
        # both models within this region.
        torch.manual_seed(2027 + idx)

        baseline_total = 0.0
        block_total = 0.0
        count = 0

        specialist = blocks.denoisers[idx]

        for clean_cpu, labels_cpu in loader:
            if count >= args.num_images:
                break

            remaining = args.num_images - count

            clean_cpu = clean_cpu[:remaining]
            labels_cpu = labels_cpu[:remaining]

            batch_size = clean_cpu.shape[0]

            # Sample on CPU for deterministic evaluation.
            sigma_cpu = sample_truncated_lognormal(
                batch_size=batch_size,
                sigma_min=low,
                sigma_max=high,
                device="cpu",
            )
            epsilon_cpu = torch.randn_like(clean_cpu)

            clean = clean_cpu.to(device)
            labels = labels_cpu.to(device)
            sigmas = sigma_cpu.to(device)
            epsilon = epsilon_cpu.to(device)

            # Identical clean images, sigmas and noise
            # for both denoisers.
            baseline_loss = edm_training_loss(
                baseline,
                clean,
                labels,
                sigmas=sigmas,
                epsilon=epsilon,
            )

            block_loss = edm_training_loss(
                specialist,
                clean,
                labels,
                sigmas=sigmas,
                epsilon=epsilon,
            )

            if not (
                torch.isfinite(baseline_loss)
                and torch.isfinite(block_loss)
            ):
                raise RuntimeError("Non-finite evaluation loss")

            baseline_total += baseline_loss.item() * batch_size
            block_total += block_loss.item() * batch_size
            count += batch_size

        if count != args.num_images:
            raise RuntimeError("Insufficient evaluation images")

        baseline_mean = baseline_total / count
        block_mean = block_total / count

        results.append((baseline_mean, block_mean))

        print(
            f"Region {idx + 1} "
            f"sigma=[{low:.5f}, {high:.5f}]"
        )
        print(f"  Baseline EDM loss: {baseline_mean:.6f}")
        print(f"  Block EDM loss:    {block_mean:.6f}")
        print()

    print("Summary (lower is better within each region)")
    print("Region | Baseline | DiffusionBlocks")

    for idx, (baseline_loss, block_loss) in enumerate(results):
        print(
            f"{idx + 1:6d} | "
            f"{baseline_loss:8.5f} | "
            f"{block_loss:15.5f}"
        )

    print()
    print("Held-out denoising evaluation: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--baseline",
        default="runs/pilot_baseline.pt",
    )
    parser.add_argument(
        "--blocks",
        default="runs/pilot_blocks.pt",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    args = parser.parse_args()

    if (
        args.num_images < 1
        or args.batch_size < 1
    ):
        parser.error("Invalid evaluation size")

    main(args)
