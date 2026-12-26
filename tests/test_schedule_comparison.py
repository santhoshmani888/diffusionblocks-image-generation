
import math
from collections import Counter
from statistics import NormalDist

from dblocks.noise import equal_probability_boundaries
from dblocks.sampler import get_edm_sigmas


def quantile_schedule(num_steps=50):
    normal = NormalDist(mu=-1.2, sigma=1.2)

    q_min = normal.cdf(math.log(0.002))
    q_max = normal.cdf(math.log(80.0))

    sigmas = []

    for i in range(num_steps):
        q = q_max + (q_min - q_max) * i / (num_steps - 1)
        sigmas.append(math.exp(normal.inv_cdf(q)))

    sigmas[0] = 80.0
    sigmas[-1] = 0.002

    return sigmas


def block_counts(sigmas):
    bounds = equal_probability_boundaries(3)
    intervals = list(zip(bounds[:-1], bounds[1:]))[::-1]

    counts = Counter()

    for sigma in sigmas:
        sigma = min(max(float(sigma), 0.002), 80.0)

        for idx, (low, high) in enumerate(intervals):
            if low <= sigma <= high:
                counts[idx + 1] += 1
                break

    return [counts[i] for i in (1, 2, 3)]


karras = get_edm_sigmas(num_steps=50)[:-1].tolist()
quantile = quantile_schedule(50)

print("Karras schedule:", block_counts(karras))
print("Quantile schedule:", block_counts(quantile))

assert sum(block_counts(karras)) == 50
assert sum(block_counts(quantile)) == 50

print("Schedule comparison: PASS")
