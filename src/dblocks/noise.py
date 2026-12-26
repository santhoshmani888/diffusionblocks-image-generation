
import math
from statistics import NormalDist

import torch


SIGMA_MIN = 0.002
SIGMA_MAX = 80.0
P_MEAN = -1.2
P_STD = 1.2


def equal_probability_boundaries(
    num_blocks: int = 3,
    sigma_min: float = SIGMA_MIN,
    sigma_max: float = SIGMA_MAX,
    p_mean: float = P_MEAN,
    p_std: float = P_STD,
) -> list[float]:
    """
    Return ascending sigma boundaries.

    For B=3, returns 4 boundaries:
        [sigma_min, boundary_1, boundary_2, sigma_max]

    Each interval contains 1/B of the probability
    mass of the truncated log-normal distribution.
    """
    if num_blocks < 1:
        raise ValueError("num_blocks must be >= 1")
    if not 0 < sigma_min < sigma_max:
        raise ValueError("Require 0 < sigma_min < sigma_max")
    if p_std <= 0:
        raise ValueError("p_std must be positive")

    normal = NormalDist(mu=p_mean, sigma=p_std)

    q_min = normal.cdf(math.log(sigma_min))
    q_max = normal.cdf(math.log(sigma_max))

    boundaries = []

    for i in range(num_blocks + 1):
        q = q_min + (q_max - q_min) * i / num_blocks

        if i == 0:
            sigma = sigma_min
        elif i == num_blocks:
            sigma = sigma_max
        else:
            sigma = math.exp(normal.inv_cdf(q))

        boundaries.append(sigma)

    return boundaries


def sample_truncated_lognormal(
    batch_size: int,
    sigma_min: float = SIGMA_MIN,
    sigma_max: float = SIGMA_MAX,
    p_mean: float = P_MEAN,
    p_std: float = P_STD,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample sigma using inverse-CDF sampling."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not 0 < sigma_min < sigma_max:
        raise ValueError("Require 0 < sigma_min < sigma_max")
    if p_std <= 0:
        raise ValueError("p_std must be positive")

    normal = NormalDist(mu=p_mean, sigma=p_std)

    q_min = normal.cdf(math.log(sigma_min))
    q_max = normal.cdf(math.log(sigma_max))

    u = torch.rand(
        batch_size,
        device=device,
        dtype=torch.float32,
    )

    q = q_min + (q_max - q_min) * u

    # Inverse standard normal CDF using erfinv.
    q = q.clamp(1e-7, 1 - 1e-7)

    log_sigma = (
        p_mean
        + p_std * math.sqrt(2.0)
        * torch.erfinv(2.0 * q - 1.0)
    )

    return log_sigma.exp()
