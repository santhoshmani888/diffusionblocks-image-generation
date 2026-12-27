
import torch
from torch import nn

from dblocks.edm import (
    EDMPreconditioner,
    edm_training_loss,
)


class TinyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, t, labels):
        return self.scale * x


def test_grad_accum():
    torch.manual_seed(42)

    clean = torch.randn(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 3])
    sigmas = torch.tensor([0.02, 0.2, 0.8, 2.0])
    epsilon = torch.randn_like(clean)

    # A: One full batch containing four examples.
    full = EDMPreconditioner(TinyDenoiser())
    optimizer_full = torch.optim.SGD(
        full.parameters(), lr=1e-3
    )

    full_loss = edm_training_loss(
        full,
        clean,
        labels,
        sigmas=sigmas,
        epsilon=epsilon,
    )

    full_loss.backward()

    grad_full = full.model.scale.grad.detach().clone()

    optimizer_full.step()

    # B: Two microbatches, one accumulated update.
    accum = EDMPreconditioner(TinyDenoiser())
    optimizer_accum = torch.optim.SGD(
        accum.parameters(), lr=1e-3
    )

    optimizer_accum.zero_grad(set_to_none=True)

    total_loss = 0.0

    for start in (0, 2):
        end = start + 2

        micro_loss = edm_training_loss(
            accum,
            clean[start:end],
            labels[start:end],
            sigmas=sigmas[start:end],
            epsilon=epsilon[start:end],
        )

        (micro_loss / 2).backward()

        total_loss += micro_loss.item() / 2

    grad_accum = accum.model.scale.grad.detach().clone()

    optimizer_accum.step()

    assert torch.allclose(
        grad_full,
        grad_accum,
        atol=1e-6,
        rtol=1e-5,
    )

    assert torch.allclose(
        full.model.scale,
        accum.model.scale,
        atol=1e-6,
        rtol=1e-5,
    )

    assert abs(full_loss.item() - total_loss) < 1e-6

    print("Full-batch loss:", full_loss.item())
    print("Accumulated loss:", total_loss)
    print("Full-batch gradient:", grad_full.item())
    print("Accumulated gradient:", grad_accum.item())
    print("Gradient equivalence: PASS")
    print("Optimizer equivalence: PASS")


if __name__ == "__main__":
    test_grad_accum()
