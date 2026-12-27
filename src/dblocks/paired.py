"""Batch-independent CIFAR-10 inputs for comparisons across checkpoints."""

import hashlib
import struct

import torch


PROTOCOL = "cifar10-cpu-f32-v1"


def paired_inputs(seed: int, start: int, count: int, digest=None):
    """Return CPU labels and unit Gaussian noise, keyed by seed and sample ID."""
    if start < 0 or count < 1:
        raise ValueError("Expected a nonnegative start and positive count")
    ids = range(start, start + count)
    labels = torch.arange(start, start + count, device="cpu", dtype=torch.long) % 10
    noise = torch.empty((count, 3, 32, 32), device="cpu", dtype=torch.float32)
    generator = torch.Generator(device="cpu")
    for i, sample_id in enumerate(ids):
        key = f"{PROTOCOL}:{seed}:{sample_id}".encode("ascii")
        sample_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        generator.manual_seed(sample_seed)
        noise[i].normal_(generator=generator)
        if digest is not None:
            digest.update(struct.pack("<QB", sample_id, labels[i].item()))
            digest.update(noise[i].numpy().astype("<f4", copy=False).tobytes())
    return labels, noise
