
import torch
from torch import nn

from dblocks.edm import EDMPreconditioner, edm_training_loss
from dblocks.dit import DiT


class TinyDenoiser(nn.Module):
    """Small test model with a learnable parameter."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, t, labels):
        return self.scale * x


def test_edm():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    torch.manual_seed(42)

    # Test 1: Analytical preconditioning.
    tiny = TinyDenoiser().to(device)
    edm = EDMPreconditioner(tiny).to(device)

    x = torch.randn(4, 3, 8, 8, device=device)
    labels = torch.tensor([0, 1, 2, 3], device=device)

    sigma = torch.full((4,), 0.5, device=device)

    output = edm(x, sigma, labels)

    # sigma == sigma_data == 0.5 gives c_skip = 0.5.
    # TinyDenoiser currently outputs zero.
    assert torch.allclose(output, 0.5 * x, atol=1e-6)

    print("Analytical coefficients: PASS")

    # Test 2: EDM training loss and gradients.
    loss = edm_training_loss(edm, x, labels)

    assert torch.isfinite(loss)

    loss.backward()

    assert tiny.scale.grad is not None
    assert torch.isfinite(tiny.scale.grad)
    assert tiny.scale.grad.abs() > 0

    print("EDM loss:", round(loss.item(), 6))
    print("Gradient:", round(tiny.scale.grad.item(), 6))
    print("Backward: PASS")

    # Test 3: Integration with our DiT-S/2.
    model = DiT().to(device)
    model.eval()

    full_edm = EDMPreconditioner(model).to(device)

    images = torch.randn(1, 3, 32, 32, device=device)
    sigmas = torch.tensor([0.5], device=device)
    classes = torch.tensor([4], device=device)

    with torch.no_grad():
        denoised = full_edm(images, sigmas, classes)

    assert denoised.shape == images.shape
    assert torch.isfinite(denoised).all()

    # Our DiT final layer starts at zero.
    assert torch.allclose(
        denoised, 0.5 * images, atol=1e-5
    )

    print("DiT + EDM integration: PASS")
    print("Device:", device)
    print("Output:", tuple(denoised.shape))


if __name__ == "__main__":
    test_edm()
