"""Independent scalar reconstruction of the schedules and saved-result checks."""
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parent
REGIONS = ("High", "Mid", "Low")


def schedule(name, steps=50):
    if steps < 2 or name not in ("karras", "quantile"):
        raise ValueError("Expected karras or quantile and at least two steps")
    dist = NormalDist(-1.2, 1.2)
    lo, hi = 0.002, 80.0
    q0, q1 = dist.cdf(math.log(lo)), dist.cdf(math.log(hi))
    for i in range(steps):
        t = i / (steps - 1)
        if i == 0 or i == steps - 1:
            yield hi if i == 0 else lo
        elif name == "karras":
            yield ((1-t)*hi**(1/7) + t*lo**(1/7))**7
        else:
            yield math.exp(dist.inv_cdf((1-t)*q1 + t*q0))


def audit():
    with (ROOT / "runs/specialization_100epochs.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 12:
        raise ValueError("Expected a 3 by 4 loss matrix")
    bounds = []
    for region in REGIONS:
        group = [r for r in rows if r["region"] == region + " noise"]
        intervals = {(float(r["sigma_low"]), float(r["sigma_high"])) for r in group}
        losses = {r["denoiser"]: float(r["weighted_edm_loss"]) for r in group}
        if len(intervals) != 1 or len(losses) != 4 or len(group) != 4:
            raise ValueError(region)
        bounds.append(intervals.pop())
        best = min(REGIONS, key=lambda k: losses[k+" block"])
        gap = losses[region+" block"] / losses["Baseline B=1"] - 1
        print(f"{region}: best specialist {best}, assigned vs baseline {gap:+.2%}")
    for name in ("karras", "quantile"):
        grid = list(schedule(name))
        counts = [sum(lo <= x < hi or x == hi == 80 for x in grid)
                  for lo, hi in bounds]
        if sum(counts) != len(grid):
            raise ValueError("Routing mismatch")
        print(f"{name}: high/mid/low {counts}, first step {grid[0]:.2f} -> {grid[1]:.2f}")
    models = json.loads((ROOT / "results/final_metrics.json").read_text())["models"]
    a, b = models["baseline"], models["blocks3"]
    speed = "sampling_images_per_second_batch32"
    memory = "peak_training_tensor_allocation_mib_microbatch32"
    fid = "test_clean_fid_50k"
    print(f"Throughput ratio {b[speed]/a[speed]:.2f}x, tensor peak reduction "
          f"{1-b[memory]/a[memory]:.1%}, FID delta {b[fid]-a[fid]:+.3f}")


if __name__ == "__main__":
    audit()
