
import random
from pathlib import Path

import torch


def capture_rng_state():
    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()

    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])

    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])

    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def save_checkpoint(
    path,
    model,
    optimizers,
    step,
    update_counts,
    examples_seen,
    config,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "step": step,
        "model": model.state_dict(),
        "optimizers": [
            optimizer.state_dict()
            for optimizer in optimizers
        ],
        "update_counts": list(update_counts),
        "examples_seen": examples_seen,
        "config": dict(config),
        "rng": capture_rng_state(),
    }

    # Avoid leaving a partially written checkpoint.
    temporary = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)



def load_checkpoint(path, model, optimizers, device):
    # Load checkpoint storage onto CPU first.
    # CPU RNG states must remain CPU ByteTensors.
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    # Model parameters are copied into the model's
    # existing device (MPS or CUDA).
    model.load_state_dict(checkpoint["model"])

    if len(optimizers) != len(checkpoint["optimizers"]):
        raise ValueError("Optimizer count mismatch")

    # PyTorch moves optimizer tensor states to the
    # appropriate parameter devices on load.
    for optimizer, state in zip(
        optimizers, checkpoint["optimizers"]
    ):
        optimizer.load_state_dict(state)

    return checkpoint
