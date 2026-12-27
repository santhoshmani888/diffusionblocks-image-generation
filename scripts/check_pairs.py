"""Small paired export with two real checkpoints. No FID scoring or training."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    args = parser.parse_args()
    modes = ("baseline", "blocks")
    paths = [args.checkpoint_dir / f"{m}_100epochs.pt" for m in modes]
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing {path.name} in checkpoint directory")

    reports = []
    with tempfile.TemporaryDirectory(prefix="paired-") as tmp:
        for mode, path, batch in zip(modes, paths, (5, 4)):
            folder = Path(tmp) / mode
            subprocess.run([
                sys.executable, "-m", "dblocks.export_samples",
                "--paired", "--schedule", "karras", "--seed", "42",
                "--mode", mode, "--checkpoint", str(path),
                "--num-images", "10", "--batch-size", str(batch),
                "--num-steps", "4", "--cfg-scale", "2",
                "--output-dir", str(folder),
            ], check=True)
            report = json.loads((folder / "metadata.json").read_text())
            if report["class_counts"] != [1]*10 or len(list(folder.glob("*.png"))) != 10:
                raise RuntimeError(f"{mode}: incomplete export")
            reports.append(report)
            print(mode, report["checkpoint_step"], report["input_sha256"], flush=True)
    for key in ("input_sha256", "input_protocol", "schedule", "cfg_scale", "num_steps"):
        if reports[0][key] != reports[1][key]:
            raise RuntimeError(f"Mismatch in {key}")
    print("Paired inputs: PASS")


if __name__ == "__main__":
    main()
