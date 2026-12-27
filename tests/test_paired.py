import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from dblocks import export_samples
from dblocks.paired import paired_inputs
from dblocks.sampler import sample_edm


def test_inputs_are_independent_of_rng_and_batch_size():
    before = torch.get_rng_state()
    full, split = hashlib.sha256(), hashlib.sha256()
    labels, noise = paired_inputs(42, 0, 13, full)
    assert torch.equal(before, torch.get_rng_state())
    torch.randn(31)
    a = paired_inputs(42, 0, 5, split)
    b = paired_inputs(42, 5, 8, split)
    assert torch.equal(labels, torch.arange(13) % 10)
    assert torch.equal(noise, torch.cat([a[1], b[1]]))
    assert full.digest() == split.digest()
    assert not torch.equal(noise, paired_inputs(43, 0, 13)[1])
    assert not torch.equal(noise[0], noise[10])


class Spy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = None

    def forward(self, x, sigma, labels):
        if self.first is None:
            self.first = x.clone()
        return torch.zeros_like(x)


@pytest.mark.parametrize("schedule", ["karras", "quantile"])
def test_noise_scaled_once(schedule):
    model = Spy()
    labels, noise = paired_inputs(7, 0, 2)
    original = noise.clone()
    sample_edm(model, labels, num_steps=3, schedule=schedule, initial_noise=noise)
    torch.testing.assert_close(model.first, original * 80)
    assert torch.equal(noise, original)
    assert model.training


def test_wrong_shape_rejected():
    with pytest.raises(ValueError, match="initial_noise"):
        sample_edm(Spy(), torch.tensor([0]), initial_noise=torch.zeros(3, 32, 32))


def test_export_pairs_real_sampler_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(export_samples, "get_device", lambda: torch.device("cpu"))
    seen = []

    def load(mode, checkpoint, device):
        torch.randn(7 if mode == "baseline" else 17)
        return Spy(), "quantile", 1

    real_sample = export_samples.sample_edm

    def capture(model, labels, **kwargs):
        # Reset the spy for every sampling batch.
        model.first = None
        output = real_sample(model, labels, **kwargs)

        assert model.first is not None
        assert model.first.shape[0] == len(labels)

        seen.append(model.first)
        return output

    monkeypatch.setattr(export_samples, "sample_edm", capture)
    monkeypatch.setattr(export_samples, "load_denoiser", load)
    reports, inputs = [], []
    for mode, batch in [("baseline", 3), ("blocks", 2)]:
        seen.clear()
        folder = tmp_path / mode
        export_samples.main(SimpleNamespace(
            paired=True, mode=mode, checkpoint="test.pt", output_dir=folder,
            seed=42, batch_size=batch, num_images=5, num_steps=3,
            cfg_scale=2.0, schedule="karras",
        ))
        reports.append(json.loads((folder / "metadata.json").read_text()))
        assert sum(len(x) for x in seen) == 5
        inputs.append(torch.cat(seen))
    assert reports[0]["input_sha256"] == reports[1]["input_sha256"]
    assert torch.equal(inputs[0], inputs[1])
    assert torch.equal(inputs[0], paired_inputs(42, 0, 5)[1] * 80)


def test_paired_mode_requires_schedule():
    with pytest.raises(ValueError, match="schedule"):
        export_samples.main(SimpleNamespace(paired=True, schedule=None))
