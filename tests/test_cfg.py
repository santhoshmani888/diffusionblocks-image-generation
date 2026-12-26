
import torch
from torch import nn

from dblocks.sampler import guided_denoise, sample_edm


class LabelDenoiser(nn.Module):
    """Return a fixed, label-dependent denoising prediction."""

    def forward(self, z, sigma, labels):
        value = labels.float().reshape(-1, 1, 1, 1) / 10.0
        return torch.ones_like(z) * value


def test_cfg():
    model = LabelDenoiser()

    z = torch.randn(2, 3, 8, 8)
    sigma = torch.ones(2)
    labels = torch.tensor([2, 5])

    cond = model(z, sigma, labels)
    uncond = model(
        z, sigma, torch.full_like(labels, 10)
    )

    # CFG scale 0 -> unconditional prediction.
    out0 = guided_denoise(
        model, z, sigma, labels, cfg_scale=0.0
    )
    assert torch.allclose(out0, uncond)

    # CFG scale 1 -> conditional prediction.
    out1 = guided_denoise(
        model, z, sigma, labels, cfg_scale=1.0
    )
    assert torch.allclose(out1, cond)

    # CFG scale 2 -> extrapolation.
    out2 = guided_denoise(
        model, z, sigma, labels, cfg_scale=2.0
    )

    expected = uncond + 2.0 * (cond - uncond)
    assert torch.allclose(out2, expected)

    print("CFG scale 0: PASS")
    print("CFG scale 1: PASS")
    print("CFG scale 2: PASS")

    # Integration with the Euler sampler.
    samples = sample_edm(
        model,
        labels,
        num_steps=4,
        image_shape=(3, 8, 8),
        cfg_scale=2.0,
    )

    assert samples.shape == (2, 3, 8, 8)
    assert torch.isfinite(samples).all()

    # Constant denoising prediction + terminal Euler
    # step should recover the guided prediction.
    assert torch.allclose(
        samples, expected, atol=1e-4
    )

    print("CFG + Euler integration: PASS")
    print("All CFG tests: PASS")


if __name__ == "__main__":
    test_cfg()
