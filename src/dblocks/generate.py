
import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from dblocks.blocks import (
    DiffusionBlocks,
    DiffusionBlocksSamplingAdapter,
)
from dblocks.dit import DiT
from dblocks.edm import EDMPreconditioner
from dblocks.sampler import sample_edm
from dblocks.train import get_device


def main(args):
    torch.manual_seed(args.seed)
    device = get_device()

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["config"]["mode"] != args.mode:
        raise ValueError(
            "Checkpoint mode does not match requested model"
        )

    if args.mode == "baseline":
        model = EDMPreconditioner(DiT())

    else:
        model = DiffusionBlocks(
            num_blocks=3,
            total_depth=12,
            gamma=0.05,
        )

    model.load_state_dict(checkpoint["model"])
    model = model.to(device)
    model.eval()

    if args.mode == "blocks":
        denoiser = DiffusionBlocksSamplingAdapter(model)
        schedule = "quantile"
    else:
        denoiser = model
        schedule = "karras"

    if args.schedule is not None:
        schedule = args.schedule

    # Cycle through CIFAR-10 class labels.
    labels = (
        torch.arange(args.num_images, device=device) % 10
    )

    samples = sample_edm(
        denoiser,
        labels,
        num_steps=args.num_steps,
        cfg_scale=2.0,
        schedule=schedule,
    )

    assert samples.shape == (
        args.num_images, 3, 32, 32
    )
    assert torch.isfinite(samples).all()

    # Training images were normalized to [-1, 1].
    # Convert back to [0, 1] for PNG visualization.
    images = (samples.clamp(-1, 1) + 1) / 2

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    save_image(
        images.cpu(),
        output,
        nrow=min(4, args.num_images),
    )

    print("Model:", args.mode)
    print("Checkpoint step:", checkpoint["step"])
    print("Device:", device)
    print("Schedule:", schedule)
    print("Euler steps:", args.num_steps)
    print("Generated shape:", tuple(samples.shape))
    print("Raw sample range:", (
        samples.min().item(),
        samples.max().item(),
    ))
    print("Saved:", output)
    print("Checkpoint generation: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["baseline", "blocks"],
        required=True,
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-images", type=int, default=4)
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--schedule", choices=["karras", "quantile"])
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.num_images < 1 or args.num_steps < 2:
        parser.error("Invalid sample count or step count")

    main(args)
