import pytest

import torch
import torch.nn.functional as F

from dblocks.data import get_cifar10_loader
from dblocks.dit import DiT
from dblocks.edm import EDMPreconditioner


@pytest.mark.integration
def test_overfit():
    torch.manual_seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    # Fixed, very small training batch.
    loader = get_cifar10_loader(batch_size=2)
    clean, labels = next(iter(loader))

    clean = clean.to(device)
    labels = labels.to(device)

    # Fixed sigma and epsilon for every optimizer update.
    sigma = torch.full(
        (clean.shape[0],),
        0.5,
        device=device,
    )

    epsilon = torch.randn_like(clean)

    noisy = (
        clean
        + sigma[:, None, None, None] * epsilon
    )

    model = DiT().to(device)

    # Disable classifier-free dropout for this experiment.
    model.y_embedder.dropout_prob = 0.0

    denoiser = EDMPreconditioner(model).to(device)
    denoiser.train()

    optimizer = torch.optim.AdamW(
        denoiser.parameters(),
        lr=1e-4,
        weight_decay=0.0,
    )

    # At sigma = sigma_data = 0.5:
    # EDM weight is 8.
    weight = (
        (sigma.square() + 0.5**2)
        / (sigma * 0.5).square()
    )

    def compute_loss():
        prediction = denoiser(noisy, sigma, labels)

        mse = (
            (prediction - clean)
            .square()
            .flatten(1)
            .mean(dim=1)
        )

        return (weight * mse).mean()

    with torch.no_grad():
        initial_loss = compute_loss().item()

    print(f"Initial loss: {initial_loss:.6f}")

    num_steps = 30

    for step in range(1, num_steps + 1):
        optimizer.zero_grad(set_to_none=True)

        loss = compute_loss()
        loss.backward()

        optimizer.step()

        if step == 1 or step % 5 == 0:
            print(
                f"Step {step:02d} | "
                f"Loss {loss.item():.6f}"
            )

    with torch.no_grad():
        final_loss = compute_loss().item()

    reduction = (
        (initial_loss - final_loss)
        / initial_loss
    ) * 100

    print()
    print(f"Initial loss: {initial_loss:.6f}")
    print(f"Final loss:   {final_loss:.6f}")
    print(f"Reduction:    {reduction:.2f}%")

    assert torch.isfinite(torch.tensor(final_loss))

    # Basic learning sanity check, not a quality target.
    assert final_loss < initial_loss, (
        "Fixed-batch loss did not decrease"
    )

    print("Fixed-batch learning: PASS")


if __name__ == "__main__":
    test_overfit()
