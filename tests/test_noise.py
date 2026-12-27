
import math
from statistics import NormalDist

import torch

from dblocks.noise import (
    equal_probability_boundaries,
    sample_truncated_lognormal,
)


def test_noise():
    bounds = equal_probability_boundaries(num_blocks=3)

    print("Sigma boundaries:", [round(x, 6) for x in bounds])

    assert len(bounds) == 4
    assert bounds[0] == 0.002
    assert bounds[-1] == 80.0
    assert all(a < b for a, b in zip(bounds, bounds[1:]))

    normal = NormalDist(mu=-1.2, sigma=1.2)

    q = [
        normal.cdf(math.log(sigma))
        for sigma in bounds
    ]

    masses = [q[i + 1] - q[i] for i in range(3)]

    assert max(masses) - min(masses) < 1e-8

    print("Equal-probability boundaries: PASS")

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    for i in range(3):
        low, high = bounds[i], bounds[i + 1]

        samples = sample_truncated_lognormal(
            batch_size=4096,
            sigma_min=low,
            sigma_max=high,
            device=device,
        )

        assert samples.shape == (4096,)
        assert torch.isfinite(samples).all()
        assert samples.min().item() >= low - 1e-5
        assert samples.max().item() <= high + 1e-4

        print(
            f"Interval {i}: "
            f"[{low:.5f}, {high:.5f}] | "
            f"sample mean={samples.mean().item():.5f}"
        )

    print("Truncated sigma sampling: PASS")
    print("Device:", device)


if __name__ == "__main__":
    test_noise()
