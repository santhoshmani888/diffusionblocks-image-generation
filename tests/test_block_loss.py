
import torch
from torch import nn

from dblocks.edm import (
    EDMPreconditioner,
    edm_training_loss,
)
from dblocks.noise import (
    equal_probability_boundaries,
    sample_truncated_lognormal,
)


class TinyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, t, labels):
        return self.scale * x


def test_block_loss():
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    torch.manual_seed(42)

    denoiser = EDMPreconditioner(
        TinyDenoiser()
    ).to(device)

    clean = torch.randn(8, 3, 8, 8, device=device)
    labels = torch.randint(0, 10, (8,), device=device)
    epsilon = torch.randn_like(clean)

    bounds = equal_probability_boundaries(3)

    # Ascending boundaries, high-noise block first.
    intervals = list(zip(bounds[:-1], bounds[1:]))[::-1]

    for block_idx, (low, high) in enumerate(intervals):
        sigmas = sample_truncated_lognormal(
            batch_size=8,
            sigma_min=low,
            sigma_max=high,
            device=device,
        )

        loss1 = edm_training_loss(
            denoiser,
            clean,
            labels,
            sigmas=sigmas,
            epsilon=epsilon,
        )

        loss2 = edm_training_loss(
            denoiser,
            clean,
            labels,
            sigmas=sigmas,
            epsilon=epsilon,
        )

        # Same inputs/noise must produce same loss.
        assert torch.allclose(loss1, loss2)
        assert torch.isfinite(loss1)

        denoiser.zero_grad(set_to_none=True)
        loss1.backward()

        grad = denoiser.model.scale.grad

        assert grad is not None
        assert torch.isfinite(grad)
        assert grad.abs() > 0

        print(
            f"Block {block_idx + 1} | "
            f"sigma [{low:.4f}, {high:.4f}] | "
            f"loss {loss1.item():.5f} | "
            f"gradient PASS"
        )

    print("All block-conditioned EDM loss tests: PASS")


if __name__ == "__main__":
    test_block_loss()
