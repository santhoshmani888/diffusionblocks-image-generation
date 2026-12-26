
import torch
from torch import nn

from dblocks.blocks import (
    DiffusionBlocks,
    DiffusionBlocksSamplingAdapter,
)
from dblocks.sampler import sample_edm
from dblocks.sampler import get_edm_sigmas

class MockDiffusionBlocks(nn.Module):
    """Record block selection without transformer execution."""

    def __init__(self):
        super().__init__()

        self.calls = []

        self.intervals = [
            (0.505041, 80.0),
            (0.179632, 0.505041),
            (0.002, 0.179632),
        ]

    def select_block(self, sigma):
        for idx, (low, high) in enumerate(self.intervals):
            if low <= sigma <= high:
                return idx
        raise ValueError("Invalid sigma")

    def forward(self, z, sigma, labels, block_idx):
        self.calls.append(block_idx)

        # Deterministic, block-dependent prediction.
        values = (
            block_idx
            + labels.float().reshape(-1, 1, 1, 1) / 10
        )

        return torch.ones_like(z) * values


def test_routing():
    mock = MockDiffusionBlocks()
    adapter = DiffusionBlocksSamplingAdapter(mock)

    labels = torch.tensor([1, 7])

    samples = sample_edm(
        adapter,
        labels,
        num_steps=50,
        image_shape=(3, 8, 8),
        cfg_scale=2.0,
        schedule="quantile",
    )

    assert samples.shape == (2, 3, 8, 8)
    assert torch.isfinite(samples).all()
    step_counts = [
        mock.calls.count(idx) // 2
        for idx in range(3)
    ]

    assert max(step_counts) - min(step_counts) <= 1

    # 50 Euler steps, two denoiser evaluations
    # per step for classifier-free guidance.
    assert len(mock.calls) == 100

    assert set(mock.calls) == {0, 1, 2}

    # Noise decreases monotonically, so block
    # indices must never move backwards.
    assert mock.calls == sorted(mock.calls)

    for idx in range(3):
        print(
            f"Block {idx + 1}: "
            f"{mock.calls.count(idx)} evaluations"
        )

    print("50-step block routing: PASS")
    print("CFG routing: PASS")


def test_real_model():
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    model = DiffusionBlocks(
        num_blocks=3,
        total_depth=12,
        gamma=0.05,
    ).to(device)

    adapter = DiffusionBlocksSamplingAdapter(model)

    labels = torch.tensor([4], device=device)

    # Short integration smoke test.
    samples = sample_edm(
            adapter,
            labels,
            num_steps=4,
            cfg_scale=2.0,
            schedule="quantile",
        )

    assert samples.shape == (1, 3, 32, 32)
    assert torch.isfinite(samples).all()

    print("Real DiffusionBlocks integration: PASS")
    print("Device:", device)




def test_schedule_boundaries():
    sigmas = get_edm_sigmas(num_steps=50)

    print("First sigma:", sigmas[0].item())
    print("Last nonzero sigma:", sigmas[-2].item())

    assert sigmas[0].item() == 80.0

    assert abs(sigmas[-2].item() - 0.002) < 1e-7

    assert torch.all(sigmas[:-1] > sigmas[1:])

    print("Schedule boundary precision: PASS")



if __name__ == "__main__":
    torch.manual_seed(42)

    test_schedule_boundaries()
    test_routing()
    test_real_model()

    print("All DiffusionBlocks sampling tests: PASS")
