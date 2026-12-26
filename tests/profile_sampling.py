
import argparse
import statistics
import time

import torch

from dblocks.export_samples import load_denoiser
from dblocks.sampler import sample_edm
from dblocks.train import get_device, synchronize


@torch.inference_mode()
def main(args):
    torch.manual_seed(42)

    device = get_device()

    denoiser, schedule, checkpoint_step = load_denoiser(
        args.mode,
        args.checkpoint,
        device,
    )

    labels = (
        torch.arange(args.batch_size, device=device)
        % 10
    )

    def generate_batch():
        samples = sample_edm(
            denoiser,
            labels,
            num_steps=args.num_steps,
            cfg_scale=args.cfg_scale,
            schedule=schedule,
        )

        if not bool(torch.isfinite(samples).all().item()):
            raise RuntimeError("Non-finite generated samples")

        return samples

    print("Model:", args.mode)
    print("Checkpoint step:", checkpoint_step)
    print("Device:", device)
    print("Schedule:", schedule)
    print("Batch size:", args.batch_size)
    print("Euler steps:", args.num_steps)
    print("CFG scale:", args.cfg_scale)

    # Warm up the execution path.
    for _ in range(args.warmup):
        generate_batch()

    synchronize(device)

    durations = []

    for _ in range(args.batches):
        synchronize(device)
        start = time.perf_counter()

        generate_batch()

        synchronize(device)
        durations.append(time.perf_counter() - start)

    elapsed = sum(durations)
    total_images = args.batches * args.batch_size
    images_per_second = total_images / elapsed

    # Sampling only: excludes saving PNGs,
    # Clean-FID feature extraction and model loading.
    seconds_for_50k = 50_000 / images_per_second

    print()
    print("Results")
    print(
        f"Mean batch time: "
        f"{statistics.mean(durations):.3f} s"
    )
    print(
        f"Median batch time: "
        f"{statistics.median(durations):.3f} s"
    )
    print(f"Images/sec: {images_per_second:.3f}")
    print(
        f"Estimated 50k sampling: "
        f"{seconds_for_50k / 3600:.2f} hours"
    )
    print("Sampling profile: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["baseline", "blocks"],
        required=True,
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=2.0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--batches", type=int, default=3)

    args = parser.parse_args()

    if (
        args.batch_size < 1
        or args.num_steps < 2
        or args.warmup < 0
        or args.batches < 1
    ):
        parser.error("Invalid benchmark configuration")

    main(args)
