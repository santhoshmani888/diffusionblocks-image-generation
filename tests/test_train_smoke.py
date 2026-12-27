import pytest

import torch

from dblocks.data import get_cifar10_loader
from dblocks.dit import DiT
from dblocks.edm import EDMPreconditioner, edm_training_loss


@pytest.mark.integration
def test_train_smoke():
    torch.manual_seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    loader = get_cifar10_loader(batch_size=2)
    images, labels = next(iter(loader))

    images = images.to(device)
    labels = labels.to(device)

    model = DiT().to(device)
    denoiser = EDMPreconditioner(model).to(device)
    denoiser.train()

    optimizer = torch.optim.AdamW(
        denoiser.parameters(),
        lr=1e-4,
        weight_decay=0.0,
    )

    first_block = model.blocks[0]
    head = model.final_layer.linear

    initial_head = head.weight.detach().clone()

    print("Device:", device)
    print("Training batch:", images.shape)

    for step in range(1, 6):
        optimizer.zero_grad(set_to_none=True)

        loss = edm_training_loss(
            denoiser,
            images,
            labels,
        )

        assert torch.isfinite(loss), "Non-finite loss"

        loss.backward()

        head_grad = head.weight.grad

        assert head_grad is not None
        assert torch.isfinite(head_grad).all()

        # Initially the zero output head blocks gradients
        # to earlier layers. Later updates should unblock them.
        gate_grad = first_block.adaLN_modulation[1].weight.grad

        gate_grad_norm = (
            gate_grad.norm().item()
            if gate_grad is not None else 0.0
        )

        optimizer.step()

        print(
            f"Step {step} | "
            f"Loss {loss.item():.5f} | "
            f"First-block gate grad {gate_grad_norm:.6f}"
        )

    assert not torch.equal(
        initial_head,
        head.weight.detach(),
    ), "Optimizer did not update output head"

    assert gate_grad_norm > 0, (
        "Gradient has not reached first transformer block"
    )

    if device.type == "mps":
        torch.mps.synchronize()
        memory_mb = (
            torch.mps.current_allocated_memory() / 2**20
        )
        print(f"Current allocated MPS memory: {memory_mb:.1f} MiB")

    print("Training smoke test: PASS")


if __name__ == "__main__":
    test_train_smoke()
