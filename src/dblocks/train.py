
import argparse
import random
import time

import torch

from dblocks.blocks import DiffusionBlocks
from dblocks.checkpoint import (
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from dblocks.data import get_cifar10_loader
from dblocks.dit import DiT
from dblocks.edm import EDMPreconditioner, edm_training_loss
from dblocks.noise import sample_truncated_lognormal


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def make_model_and_optimizers(mode, device, lr):
    if mode == "baseline":
        model = EDMPreconditioner(DiT()).to(device)
        modules = [model]
    else:
        model = DiffusionBlocks(
            num_blocks=3,
            total_depth=12,
            gamma=0.05,
        ).to(device)
        modules = list(model.denoisers)

    optimizers = [
        torch.optim.AdamW(
            module.parameters(),
            lr=lr,
            weight_decay=0.0,
        )
        for module in modules
    ]

    return model, optimizers


def select_block(step, num_blocks, seed, schedule):
    """Step is zero-based."""

    if num_blocks == 1:
        return 0

    if schedule == "random":
        return random.randrange(num_blocks)

    # One update per block in every shuffled cycle.
    cycle = step // num_blocks
    position = step % num_blocks

    order = list(range(num_blocks))
    random.Random(seed + cycle).shuffle(order)

    return order[position]


def make_epoch_iterator(loader, generator, seed, step):
    """
    Reconstruct data ordering at a given global step.

    Assumes the current deterministic dataset transform
    and a fixed batch size.
    """

    batches_per_epoch = len(loader)
    epoch = step // batches_per_epoch
    offset = step % batches_per_epoch

    generator.manual_seed(seed + epoch)
    iterator = iter(loader)

    # Skip previously consumed batches in this epoch.
    for _ in range(offset):
        next(iterator)

    return iterator


def train(args):
    if (
            args.max_steps < 1
            or args.batch_size < 1
            or args.grad_accum_steps < 1
        ):
        raise ValueError("Training sizes must be positive")
    if args.save_every < 0:
        raise ValueError("save_every cannot be negative")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = get_device()

    model, optimizers = make_model_and_optimizers(
        args.mode, device, args.lr
    )
    model.train()

    num_blocks = len(optimizers)
    update_counts = [0] * num_blocks
    examples_seen = 0
    start_step = 0

    config = {
        "mode": args.mode,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "seed": args.seed,
        "lr": args.lr,
        "block_schedule": args.block_schedule,
        "drop_last": True,
    }

    checkpoint_path = args.checkpoint or args.resume

    checkpoint = None

    if args.resume is not None:
        checkpoint = load_checkpoint(
            args.resume, model, optimizers, device
        )

        for key, value in config.items():
            if key == "grad_accum_steps":
                saved_value = checkpoint["config"].get(key, 1)
            else:
                saved_value = checkpoint["config"][key]

            if saved_value != value:
                raise ValueError(
                    f"Resume config mismatch: {key}"
                )

        start_step = checkpoint["step"]
        update_counts = checkpoint["update_counts"]
        examples_seen = checkpoint["examples_seen"]

        print(f"Resumed from step {start_step}")

    if args.max_steps <= start_step:
        raise ValueError(
            "max_steps must exceed saved global step"
        )

    # Separate generator controls data-shuffle order.
    data_generator = torch.Generator()

    loader = get_cifar10_loader(
        root=args.data_root,
        batch_size=args.batch_size,
        train=True,
        generator=data_generator,
        drop_last=True,
    )

    microbatches_seen = start_step * args.grad_accum_steps

    data_iter = make_epoch_iterator(
        loader,
        data_generator,
        args.seed,
        microbatches_seen,
    )

    # Restore RNG after constructing model and loader.
    if checkpoint is not None:
        restore_rng_state(checkpoint["rng"])

    loss_sum = 0.0

    synchronize(device)
    start_time = time.perf_counter()


    for step in range(start_step, args.max_steps):

        # One specialist per complete optimizer update.
        block_idx = select_block(
            step,
            num_blocks,
            args.seed,
            args.block_schedule,
        )

        optimizer = optimizers[block_idx]
        optimizer.zero_grad(set_to_none=True)

        accumulated_loss = 0.0

        for micro_idx in range(args.grad_accum_steps):

            try:
                clean, labels = next(data_iter)

            except StopIteration:
                # Reconstruct the next epoch's data order.
                microbatch_position = (
                    step * args.grad_accum_steps
                    + micro_idx
                )

                data_iter = make_epoch_iterator(
                    loader,
                    data_generator,
                    args.seed,
                    microbatch_position,
                )

                clean, labels = next(data_iter)

            clean = clean.to(device)
            labels = labels.to(device)

            if args.mode == "baseline":
                sigmas = sample_truncated_lognormal(
                    batch_size=clean.shape[0],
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

            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(
                    f"Non-finite loss at step {step + 1}"
                )

            # Average microbatch gradients into one
            # effective-batch gradient.
            scaled_loss = loss / args.grad_accum_steps

            scaled_loss.backward()

            accumulated_loss += loss.item()
            examples_seen += clean.shape[0]

        # Exactly one optimizer update after all microbatches.
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        update_counts[block_idx] += 1

        step_loss = accumulated_loss / args.grad_accum_steps
        loss_sum += step_loss

        global_step = step + 1

        if (
            global_step == start_step + 1
            or global_step % args.log_every == 0
            or global_step == args.max_steps
        ):
            synchronize(device)

            elapsed = time.perf_counter() - start_time

            print(
                f"step={global_step:04d} "
                f"mode={args.mode} "
                f"block={block_idx + 1} "
                f"loss={step_loss:.5f} "
                f"effective_batch="
                f"{args.batch_size * args.grad_accum_steps} "
                f"elapsed={elapsed:.2f}s",
                flush=True,
            )

        if (
            checkpoint_path
            and args.save_every > 0
            and global_step % args.save_every == 0
        ):
            save_checkpoint(
                checkpoint_path,
                model,
                optimizers,
                global_step,
                update_counts,
                examples_seen,
                config,
            )

    synchronize(device)
    elapsed = time.perf_counter() - start_time

    if checkpoint_path:
        save_checkpoint(
            checkpoint_path,
            model,
            optimizers,
            args.max_steps,
            update_counts,
            examples_seen,
            config,
        )

    print()
    print("Training complete")
    print("Mode:", args.mode)
    print("Device:", device)
    print("Global step:", args.max_steps)
    print("Updates per block:", update_counts)
    print("Examples processed:", examples_seen)
    print(
        "Mean loss this invocation:",
        round(loss_sum / (args.max_steps - start_step), 6),
    )
    print("Elapsed seconds:", round(elapsed, 2))

    if checkpoint_path:
        print("Checkpoint:", checkpoint_path)

    print("Training runner: PASS")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["baseline", "blocks"],
        required=True,
    )
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--data-root", default="./data")

    parser.add_argument(
        "--block-schedule",
        choices=["balanced", "random"],
        default="balanced",
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
    )

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
