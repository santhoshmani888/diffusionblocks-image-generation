
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dblocks.blocks import (
    DiffusionBlocks,
    DiffusionBlocksSamplingAdapter,
)
from dblocks.dit import DiT
from dblocks.edm import EDMPreconditioner
from dblocks.sampler import sample_edm
from dblocks.train import get_device


def load_denoiser(mode, checkpoint_path, device):
    ckpt = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if ckpt["config"]["mode"] != mode:
        raise ValueError("Checkpoint/model mode mismatch")

    if mode == "baseline":
        model = EDMPreconditioner(DiT())
        schedule = "karras"
    else:
        model = DiffusionBlocks(
            num_blocks=3,
            total_depth=12,
            gamma=0.05,
        )
        schedule = "quantile"

    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    if mode == "blocks":
        model = DiffusionBlocksSamplingAdapter(model)

    return model, schedule, ckpt["step"]


def to_uint8(samples):
    """Convert EDM output [-1, 1] into RGB uint8."""

    x = samples.clamp(-1, 1)
    x = (x + 1.0) * 127.5
    return x.round().to(torch.uint8)


@torch.inference_mode()
def main(args):
    torch.manual_seed(args.seed)

    device = get_device()
    denoiser, schedule, checkpoint_step = load_denoiser(
        args.mode, args.checkpoint, device
    )
    if args.schedule is not None:
        schedule = args.schedule

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Avoid mixing new samples with older exports.
    if list(output_dir.glob("*.png")):
        raise ValueError(
            f"Output directory already contains PNGs: "
            f"{output_dir}"
        )

    saved = 0
    class_counts = [0] * 10

    while saved < args.num_images:
        batch_size = min(
            args.batch_size,
            args.num_images - saved,
        )

        # Deterministic balanced class order.
        labels = (
            torch.arange(
                saved,
                saved + batch_size,
                device=device,
            ) % 10
        )

        samples = sample_edm(
            denoiser,
            labels,
            num_steps=args.num_steps,
            cfg_scale=args.cfg_scale,
            schedule=schedule,
        )

        if not bool(torch.isfinite(samples).all().item()):
            raise RuntimeError("Generated non-finite samples")

        pixels = to_uint8(samples).cpu()
        labels_cpu = labels.cpu().tolist()

        for i in range(batch_size):
            image = pixels[i].permute(1, 2, 0).numpy()

            assert image.shape == (32, 32, 3)

            Image.fromarray(
                image,
                mode="RGB",
            ).save(
                output_dir / f"{saved + i:06d}.png"
            )

            class_counts[labels_cpu[i]] += 1

        saved += batch_size

        print(
            f"Generated {saved}/{args.num_images}",
            flush=True,
        )

    metadata = {
        "mode": args.mode,
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint_step,
        "seed": args.seed,
        "num_images": args.num_images,
        "num_steps": args.num_steps,
        "cfg_scale": args.cfg_scale,
        "schedule": schedule,
        "class_counts": class_counts,
        "image_format": "RGB PNG, 32x32, uint8",
    }

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("Class counts:", class_counts)
    print("Output directory:", output_dir)
    print("FID sample export: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["baseline", "blocks"],
        required=True,
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-images", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--cfg-scale", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--schedule",choices=["karras", "quantile"],default=None,)

    args = parser.parse_args()

    if (
        args.num_images < 1
        or args.batch_size < 1
        or args.num_steps < 2
    ):
        parser.error("Invalid sample configuration")

    main(args)
