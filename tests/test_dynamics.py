import csv

import numpy as np
import torch

from dblocks.dynamics import summarize
from dblocks.edm import edm_training_loss


def test_paired_changes(tmp_path):
    x = np.ones((3, 2, 3, 7, 4))
    x[..., 1:] = 2
    for i in range(3):
        x[:, :, i, :, i+1] = 0.75
    x[-1, :, 2, :, 3] = 1.25
    x *= np.arange(1, 8)[None, None, None, :, None]
    _, point, _ = summarize(x, tmp_path, repeats=101)
    np.testing.assert_allclose(point[0, 2], [25, 62.5])
    with (tmp_path / "changes.csv").open() as f:
        row = list(csv.DictReader(f))[4]
    assert row["region"] == "low" and row["metric"] == "gain"
    np.testing.assert_allclose([float(row[k]) for k in
                                ("change_100_minus_10_pp", "lo", "hi")], -50)


def test_per_image_reduces_to_training_loss():
    class Zero(torch.nn.Module):
        sigma_data = 0.5

        def forward(self, x, sigma, labels):
            return torch.zeros_like(x)

    args = (Zero(), torch.ones(2, 3, 2, 2), torch.tensor([0, 1]))
    kw = dict(sigmas=torch.tensor([0.5, 1.]), epsilon=torch.zeros_like(args[1]))
    loss = edm_training_loss(*args, **kw, reduction="none")
    torch.testing.assert_close(loss, torch.tensor([8., 5.]))
    torch.testing.assert_close(loss.mean(), edm_training_loss(*args, **kw))
