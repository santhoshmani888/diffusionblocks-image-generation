
import torch

from dblocks.dit import PatchEmbed


def test_patch_embedding():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model = PatchEmbed().to(device)

    x = torch.randn(4, 3, 32, 32, device=device)

    tokens = model(x)

    assert tokens.shape == (4, 256, 384)

    loss = tokens.square().mean()
    loss.backward()

    assert model.proj.weight.grad is not None
    assert torch.isfinite(model.proj.weight.grad).all()

    print("Device:", device)
    print("Input:", tuple(x.shape))
    print("Tokens:", tuple(tokens.shape))
    print("Backward:", "PASS")


if __name__ == "__main__":
    test_patch_embedding()
