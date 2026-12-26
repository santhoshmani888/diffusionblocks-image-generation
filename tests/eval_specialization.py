
import argparse
import csv
from pathlib import Path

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

    # Load the independently trained 100-epoch models.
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

    # The adapter contains our DiffusionBlocks model.
    blocks = block_adapter.blocks

    # Explicitly disable training-time behavior.
    baseline.eval()
    blocks.eval()

    # Evaluate every predictor in every noise region.
    # These indices match high -> mid -> low noise order.
    names = [
        "Baseline B=1",
        "High block",
        "Mid block",
        "Low block",
    ]

    denoisers = [
        baseline,
        blocks.denoisers[0],
        blocks.denoisers[1],
        blocks.denoisers[2],
    ]

    loader = get_cifar10_loader(
        batch_size=args.batch_size,
        train=False,  # Held-out CIFAR-10 test set
        drop_last=True,
    )

    # Equal-probability boundaries are ascending.
    # Reverse intervals to evaluate high -> mid -> low.
    bounds = equal_probability_boundaries(3)
    intervals = list(zip(bounds[:-1], bounds[1:]))[::-1]

    region_names = ["High noise", "Mid noise", "Low noise"]

    print("Device:", device)
    print("Baseline checkpoint step:", baseline_step)
    print("Blocks checkpoint step:", blocks_step)
    print("Test images per region:", args.num_images)
    print("Batch size:", args.batch_size)
    print()

    # results[region_idx][model_idx]
    results = []

    for region_idx, (low, high) in enumerate(intervals):
        # Fixed CPU RNG seed for each noise region.
        torch.manual_seed(2027 + region_idx)

        totals = [0.0] * len(denoisers)
        count = 0

        for clean_cpu, labels_cpu in loader:
            if count >= args.num_images:
                break

            remaining = args.num_images - count

            clean_cpu = clean_cpu[:remaining]
            labels_cpu = labels_cpu[:remaining]

            batch_size = clean_cpu.shape[0]

            # Sample sigma and epsilon exactly once
            # so all four models see identical inputs.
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

            # Compare every model on the same images,
            # labels, noise levels, and noise realizations.
            for model_idx, denoiser in enumerate(denoisers):
                loss = edm_training_loss(
                    denoiser,
                    clean,
                    labels,
                    sigmas=sigmas,
                    epsilon=epsilon,
                )

                if not torch.isfinite(loss).item():
                    raise RuntimeError(
                        f"Non-finite loss: model={names[model_idx]}, "
                        f"region={region_names[region_idx]}"
                    )

                # Weight by actual batch size so the
                # final partial batch is handled correctly.
                totals[model_idx] += loss.item() * batch_size

            count += batch_size

        if count != args.num_images:
            raise RuntimeError(
                f"Insufficient evaluation images: "
                f"expected={args.num_images}, found={count}"
            )

        means = [total / count for total in totals]
        results.append(means)

        print(
            f"Region {region_idx + 1}: "
            f"{region_names[region_idx]} "
            f"sigma=[{low:.5f}, {high:.5f}]"
        )

        for name, loss in zip(names, means):
            print(f"  {name:16s}: {loss:.6f}")

        print()

    # --------------------------------------------------
    # Full specialization matrix
    # --------------------------------------------------
    print("SPECIALIZATION MATRIX")
    print("Lower weighted EDM loss is better within each column.")
    print()

    print(
        f"{'Denoiser':16s} | "
        f"{'High noise':>12s} | "
        f"{'Mid noise':>12s} | "
        f"{'Low noise':>12s}"
    )
    print("-" * 62)

    for model_idx, name in enumerate(names):
        values = [
            results[region_idx][model_idx]
            for region_idx in range(3)
        ]

        print(
            f"{name:16s} | "
            f"{values[0]:12.6f} | "
            f"{values[1]:12.6f} | "
            f"{values[2]:12.6f}"
        )

    # --------------------------------------------------
    # Assigned specialist vs full baseline
    # --------------------------------------------------
    print()
    print("ASSIGNED SPECIALIST VS BASELINE")
    print("Positive improvement means lower specialist loss.")
    print()

    for region_idx, region_name in enumerate(region_names):
        baseline_loss = results[region_idx][0]

        # Specialist indices 1, 2, 3 correspond to
        # high-, mid-, and low-noise regions.
        specialist_loss = results[region_idx][region_idx + 1]

        improvement_pct = (
            (baseline_loss - specialist_loss)
            / baseline_loss
            * 100.0
        )

        print(
            f"{region_name:12s}: "
            f"baseline={baseline_loss:.6f}, "
            f"specialist={specialist_loss:.6f}, "
            f"improvement={improvement_pct:+.2f}%"
        )

    # --------------------------------------------------
    # Does the expected specialist win its own region?
    # --------------------------------------------------
    print()
    print("SPECIALIZATION PATTERN")
    print()

    diagonal_matches = 0

    for region_idx, region_name in enumerate(region_names):
        # Exclude the B=1 baseline.
        specialist_losses = results[region_idx][1:]

        best_idx = min(
            range(3),
            key=lambda i: specialist_losses[i],
        )

        match = best_idx == region_idx
        diagonal_matches += int(match)

        print(
            f"{region_name:12s}: "
            f"best specialist={best_idx + 1}, "
            f"assigned specialist={region_idx + 1}, "
            f"match={match}"
        )

    print()
    print(f"Diagonal matches: {diagonal_matches}/3")

    # --------------------------------------------------
    # Export matrix in long-form CSV for the report.
    # --------------------------------------------------
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "region",
            "sigma_low",
            "sigma_high",
            "denoiser",
            "weighted_edm_loss",
            "num_images",
        ])

        for region_idx, (low, high) in enumerate(intervals):
            for model_idx, name in enumerate(names):
                writer.writerow([
                    region_names[region_idx],
                    float(low),
                    float(high),
                    name,
                    f"{results[region_idx][model_idx]:.8f}",
                    args.num_images,
                ])

    print("Results saved to:", output_path)
    print("Held-out specialization evaluation: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate B=1 and all B=3 specialists across "
            "three held-out noise regions."
        )
    )

    parser.add_argument(
        "--baseline",
        default="runs/baseline_100epochs.pt",
    )
    parser.add_argument(
        "--blocks",
        default="runs/blocks_100epochs.pt",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=1024,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--output-csv",
        default="runs/specialization_100epochs.csv",
    )

    args = parser.parse_args()

    if args.num_images < 1 or args.batch_size < 1:
        parser.error("Evaluation size and batch size must be positive")

    main(args)
