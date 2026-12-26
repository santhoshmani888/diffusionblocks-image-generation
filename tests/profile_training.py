
import argparse
import statistics
import time

import torch

from dblocks.data import get_cifar10_loader
from dblocks.edm import edm_training_loss
from dblocks.noise import sample_truncated_lognormal
from dblocks.train import (
    get_device,
    make_model_and_optimizers,
    synchronize,
)


MIB = 1024 ** 2


def reset_memory_peak(device):
    if device.type == "cpu":
        return False

    try:
        torch.accelerator.memory.reset_peak_memory_stats(
            device
        )
        return True
    except (AttributeError, RuntimeError, NotImplementedError):
        return False


def memory_report(device, has_peak):
    if device.type == "cpu":
        print("GPU memory: N/A (CPU execution)")
        return

    if has_peak:
        peak = torch.accelerator.memory.max_memory_allocated(
            device
        )
        reserved = torch.accelerator.memory.max_memory_reserved(
            device
        )

        print(f"Peak tensor allocation: {peak / MIB:.1f} MiB")
        print(f"Peak reserved allocation: {reserved / MIB:.1f} MiB")
    else:
        print("Peak allocator counters: unavailable")

    if device.type == "mps":
        current = torch.mps.current_allocated_memory()
        driver = torch.mps.driver_allocated_memory()

        print(f"MPS current tensors: {current / MIB:.1f} MiB")
        print(f"MPS driver allocation: {driver / MIB:.1f} MiB")


def main(args):
    torch.manual_seed(42)
    device = get_device()

    model, optimizers = make_model_and_optimizers(
        args.mode,
        device,
        lr=1e-4,
    )

    model.train()

    loader = get_cifar10_loader(
        batch_size=args.batch_size,
        train=True,
    )
    iterator = iter(loader)

    num_blocks = len(optimizers)

    def one_update(update_idx):
        nonlocal iterator

        try:
            clean, labels = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            clean, labels = next(iterator)

        clean = clean.to(device)
        labels = labels.to(device)

        # Rotate specialists to cover all optimizer states.
        block_idx = update_idx % num_blocks
        optimizer = optimizers[block_idx]
        optimizer.zero_grad(set_to_none=True)

        if args.mode == "baseline":
            sigmas = sample_truncated_lognormal(
                clean.shape[0],
                device=device,
            )
            loss = edm_training_loss(
                model,
                clean,
                labels,
                sigmas=sigmas,
            )
        else:
            loss, _ = model.training_loss(
                clean,
                labels,
                block_idx=block_idx,
            )

        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        return loss.detach()

    print("Mode:", args.mode)
    print("Device:", device)
    print("Batch size:", args.batch_size)
    print("Warmup updates:", args.warmup)
    print("Measured updates:", args.steps)

    # Warmup includes initialization of AdamW state.
    for i in range(args.warmup):
        one_update(i)

    synchronize(device)

    # Reset peak memory counters after warmup.
    has_peak = reset_memory_peak(device)

    durations = []
    last_loss = None

    for i in range(args.steps):
        synchronize(device)
        start = time.perf_counter()

        last_loss = one_update(args.warmup + i)

        synchronize(device)
        durations.append(time.perf_counter() - start)

    total_seconds = sum(durations)
    total_images = args.steps * args.batch_size

    print()
    print("Results")
    print(f"Mean step time: {statistics.mean(durations)*1000:.2f} ms")
    print(f"Median step time: {statistics.median(durations)*1000:.2f} ms")
    print(f"Images/sec: {total_images / total_seconds:.2f}")
    print(f"Measured duration: {total_seconds:.2f} s")
    print(f"Final sampled loss: {last_loss.item():.5f}")

    memory_report(device, has_peak)

    print("Training profile: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        required=True,
        choices=["baseline", "blocks"],
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--steps", type=int, default=20)

    args = parser.parse_args()

    if args.batch_size < 1 or args.steps < 1:
        parser.error("Batch size and steps must be positive")

    if args.warmup < 6:
        parser.error(
            "Use at least 6 warmup steps to initialize all block optimizers"
        )

    main(args)
