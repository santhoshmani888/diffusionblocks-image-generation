"""Check the actual sampler grids against the reported routing counts."""

import pytest
import torch

from dblocks.blocks import DiffusionBlocks
from dblocks.sampler import get_edm_sigmas


@pytest.fixture(scope="module")
def router():
    # Routing uses only the intervals. Avoid allocating full denoiser weights.
    with torch.device("meta"):
        return DiffusionBlocks(num_blocks=3)


@pytest.mark.parametrize(
    "schedule, counts, second",
    [("karras", [33, 4, 13], 71.50), ("quantile", [17, 16, 17], 3.51)],
)
def test_schedule_allocation(router, schedule, counts, second):
    grid = get_edm_sigmas(num_steps=50, schedule=schedule, device="cpu")
    assert grid.shape == (51,)
    assert grid[0].item() == pytest.approx(80.0)
    assert grid[1].item() == pytest.approx(second, abs=0.01)
    assert grid[-2].item() == pytest.approx(0.002)
    assert grid[-1].item() == 0
    assert torch.all(grid[:-1] > grid[1:])
    indices = [router.select_block(s) for s in grid[:-1].tolist()]
    assert [indices.count(i) for i in range(3)] == counts
    assert indices == sorted(indices)


@pytest.mark.parametrize("index", [0, 1])
def test_exact_boundary_prefers_higher_noise(router, index):
    boundary = router.intervals[index][0]
    assert router.select_block(boundary) == index
    assert router.select_block(boundary - 1e-8) == index + 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
