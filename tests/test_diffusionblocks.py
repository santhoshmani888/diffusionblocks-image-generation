
import torch

from dblocks.blocks import DiffusionBlocks


def test_diffusionblocks():
    torch.manual_seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    model = DiffusionBlocks(
        num_blocks=3,
        total_depth=12,
        gamma=0.05,
    ).to(device)

    model.train()

    clean = torch.randn(
        2, 3, 32, 32, device=device
    )

    labels = torch.tensor([1, 7], device=device)

    print("Device:", device)

    for idx in range(3):
        low, high = model.intervals[idx]
        train_low, train_high = model.training_interval(idx)

        print(
            f"Block {idx + 1}: "
            f"nominal=[{low:.5f}, {high:.5f}] "
            f"training=[{train_low:.5f}, {train_high:.5f}]"
        )

    # Check sigma routing.
    assert model.select_block(5.0) == 0
    assert model.select_block(0.3) == 1
    assert model.select_block(0.02) == 2

    print("Sigma routing: PASS")

    # Check parameters are not shared.
    parameter_ids = [
        {id(p) for p in denoiser.parameters()}
        for denoiser in model.denoisers
    ]

    for i in range(3):
        for j in range(i + 1, 3):
            assert parameter_ids[i].isdisjoint(
                parameter_ids[j]
            )

    print("Parameter independence: PASS")

    # Train each block individually.
    for selected_idx in range(3):
        model.zero_grad(set_to_none=True)

        selected = model.denoisers[selected_idx]

        optimizer = torch.optim.AdamW(
            selected.parameters(),
            lr=1e-4,
        )

        # Snapshot one output-head tensor per block.
        before = [
            denoiser.model.final_layer.linear.weight
            .detach().clone()
            for denoiser in model.denoisers
        ]

        loss, idx = model.training_loss(
            clean,
            labels,
            block_idx=selected_idx,
        )

        assert idx == selected_idx
        assert torch.isfinite(loss)

        loss.backward()

        for block_idx, denoiser in enumerate(model.denoisers):
            grads = [
                p.grad for p in denoiser.parameters()
            ]

            if block_idx == selected_idx:
                assert any(
                    g is not None
                    and torch.isfinite(g).all()
                    and g.abs().sum().item() > 0
                    for g in grads
                )
            else:
                assert all(g is None for g in grads)

        optimizer.step()

        for block_idx, denoiser in enumerate(model.denoisers):
            after = (
                denoiser.model.final_layer.linear.weight
                .detach()
            )

            if block_idx == selected_idx:
                assert not torch.equal(
                    before[block_idx], after
                )
            else:
                assert torch.equal(
                    before[block_idx], after
                )

        print(
            f"Block {selected_idx + 1} | "
            f"Loss {loss.item():.5f} | "
            "Gradient isolation PASS"
        )

    baseline_params = 32_475_660
    block_params = sum(
        p.numel() for p in model.parameters()
    )

    print()
    print(f"Baseline parameters: {baseline_params:,}")
    print(f"DiffusionBlocks parameters: {block_params:,}")
    print(
        "Parameter ratio:",
        f"{block_params / baseline_params:.3f}x",
    )

    print("All DiffusionBlocks tests: PASS")


if __name__ == "__main__":
    test_diffusionblocks()
