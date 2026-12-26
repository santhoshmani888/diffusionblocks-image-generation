
import torch
import torch.nn.functional as F

from dblocks.dit import DiT


def test_dit_model():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    torch.manual_seed(42)

    model = DiT().to(device)
    model.train()

    batch_size = 2

    noisy_images = torch.randn(
        batch_size, 3, 32, 32, device=device
    )

    timesteps = torch.rand(batch_size, device=device)

    labels = torch.tensor([1, 7], device=device)

    output = model(noisy_images, timesteps, labels)

    assert output.shape == noisy_images.shape
    assert torch.isfinite(output).all()

    # DiT initializes its final projection to zero.
    assert torch.allclose(
        output,
        torch.zeros_like(output),
        atol=1e-6,
    )

    # Use a nonzero target so the zero-initialized head
    # receives a meaningful gradient.
    target = torch.randn_like(output)

    loss = F.mse_loss(output, target)
    loss.backward()

    final_grad = model.final_layer.linear.weight.grad

    assert final_grad is not None
    assert torch.isfinite(final_grad).all()
    assert final_grad.abs().sum() > 0

    params = sum(p.numel() for p in model.parameters())

    print("Device:", device)
    print("Parameters:", f"{params:,}")
    print("Input:", tuple(noisy_images.shape))
    print("Output:", tuple(output.shape))
    print("Zero initialization: PASS")
    print("Backward: PASS")


if __name__ == "__main__":
    test_dit_model()
