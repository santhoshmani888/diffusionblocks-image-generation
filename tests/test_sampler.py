
import torch
from torch import nn

from dblocks.sampler import (
    get_edm_sigmas,
    euler_step,
    sample_edm,
)
from dblocks.dit import DiT
from dblocks.edm import EDMPreconditioner


class PerfectDenoiser(nn.Module):
    """Always predicts a known constant clean image."""

    def forward(self, z, sigma, labels):
        return torch.full_like(z, 0.25)


def test_schedule():
    sigmas = get_edm_sigmas(num_steps=50)

    assert len(sigmas) == 51
    assert torch.all(sigmas[:-1] > sigmas[1:])
    assert torch.isclose(sigmas[0], torch.tensor(80.0))
    assert sigmas[-1].item() == 0.0

    print("Noise schedule: PASS")


def test_euler_mathematics():
    clean = torch.randn(2, 3, 8, 8)
    epsilon = torch.randn_like(clean)

    sigma = torch.tensor(5.0)
    next_sigma = torch.tensor(2.0)

    noisy = clean + sigma * epsilon

    result = euler_step(
        noisy, clean, sigma, next_sigma
    )

    expected = clean + next_sigma * epsilon

    assert torch.allclose(
        result, expected, atol=1e-5
    )

    print("Euler numerical correctness: PASS")


def test_perfect_denoiser():
    device = torch.device("cpu")

    denoiser = PerfectDenoiser()
    labels = torch.tensor([0, 1], device=device)

    samples = sample_edm(
        denoiser,
        labels,
        num_steps=4,
        image_shape=(3, 8, 8),
    )

    # A perfect constant denoiser must recover
    # its target at the terminal sigma=0 step.
    assert torch.allclose(
        samples,
        torch.full_like(samples, 0.25),
        atol=1e-4,
    )

    print("Perfect denoiser integration: PASS")


def test_dit_sampling():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model = DiT().to(device)
    denoiser = EDMPreconditioner(model).to(device)

    labels = torch.tensor([1], device=device)

    samples = sample_edm(
        denoiser,
        labels,
        num_steps=4,
    )

    assert samples.shape == (1, 3, 32, 32)
    assert torch.isfinite(samples).all()

    print("DiT sampler integration: PASS")
    print("Device:", device)
    print("Sample shape:", tuple(samples.shape))


if __name__ == "__main__":
    torch.manual_seed(42)

    test_schedule()
    test_euler_mathematics()
    test_perfect_denoiser()
    test_dit_sampling()

    print("All sampler tests: PASS")
