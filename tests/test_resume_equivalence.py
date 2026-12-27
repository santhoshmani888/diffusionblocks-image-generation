import pytest

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch


def run_training(mode, steps, checkpoint, resume=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"

    command = [
        sys.executable,
        "-m", "dblocks.train",
        "--mode", mode,
        "--max-steps", str(steps),
        "--batch-size", "2",
        "--grad-accum-steps", "2",
        "--seed", "42",
        "--log-every", "100",
    ]

    if resume is None:
        command += ["--checkpoint", str(checkpoint)]
    else:
        command += ["--resume", str(resume)]

    subprocess.run(
        command,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )


def compare_states(a, b, path="root"):
    """Recursively compare model and optimizer states."""

    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor), path
        assert a.shape == b.shape, path

        torch.testing.assert_close(
            a, b,
            rtol=1e-5,
            atol=1e-6,
            msg=lambda msg: f"{path}: {msg}",
        )
        return

    if isinstance(a, dict):
        assert isinstance(b, dict), path
        assert a.keys() == b.keys(), path

        for key in a:
            compare_states(
                a[key], b[key], f"{path}.{key}"
            )
        return

    if isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)), path
        assert len(a) == len(b), path

        for i, (x, y) in enumerate(zip(a, b)):
            compare_states(x, y, f"{path}[{i}]")
        return

    assert a == b, f"Mismatch at {path}: {a} != {b}"


def main(mode):
    total_steps = 6 if mode == "baseline" else 9
    split_steps = 3 if mode == "baseline" else 6

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)

        continuous_path = root / "continuous.pt"
        resumed_path = root / "resumed.pt"

        print(f"Testing mode: {mode}", flush=True)

        # A: Full uninterrupted run.
        run_training(
            mode,
            total_steps,
            continuous_path,
        )

        # B: Interrupt after split_steps.
        run_training(
            mode,
            split_steps,
            resumed_path,
        )

        # Continue from the saved checkpoint.
        run_training(
            mode,
            total_steps,
            resumed_path,
            resume=resumed_path,
        )

        continuous = torch.load(
            continuous_path,
            map_location="cpu",
            weights_only=True,
        )

        resumed = torch.load(
            resumed_path,
            map_location="cpu",
            weights_only=True,
        )

        assert continuous["step"] == resumed["step"]
        assert continuous["update_counts"] == resumed["update_counts"]
        assert continuous["examples_seen"] == resumed["examples_seen"]

        compare_states(
            continuous["model"],
            resumed["model"],
            path="model",
        )

        compare_states(
            continuous["optimizers"],
            resumed["optimizers"],
            path="optimizers",
        )

        print("Final model states: PASS")
        print("AdamW optimizer states: PASS")
        print("Global step:", resumed["step"])
        print("Updates per block:", resumed["update_counts"])
        print("Resume equivalence: PASS")


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["baseline", "blocks"])
def test_resume_equivalence(mode):
    main(mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        required=True,
        choices=["baseline", "blocks"],
    )

    args = parser.parse_args()
    main(args.mode)
