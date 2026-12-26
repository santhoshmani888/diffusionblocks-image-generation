
import torch
from dblocks.dit import DiTBlock


def test_dit_block():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    torch.manual_seed(42)

    block = DiTBlock().to(device)

    x = torch.randn(2, 256, 384, device=device)
    c = torch.randn(2, 384, device=device)

    out = block(x, c)

    assert out.shape == x.shape

    # AdaLN-Zero makes the block an identity at initialization.
    assert torch.allclose(out, x, atol=1e-6)

    loss = out.square().mean()
    loss.backward()

    modulation_grad = block.adaLN_modulation[1].weight.grad

    assert modulation_grad is not None
    assert torch.isfinite(modulation_grad).all()

    print("Input:", tuple(x.shape))
    print("Conditioning:", tuple(c.shape))
    print("Output:", tuple(out.shape))
    print("Identity initialization: PASS")
    print("Backward: PASS")


if __name__ == "__main__":
    test_dit_block()
