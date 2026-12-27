import pytest

import json
from pathlib import Path

import numpy as np
from PIL import Image


def validate(folder):
    folder = Path(folder)

    images = sorted(folder.glob("*.png"))

    assert len(images) == 20

    for path in images:
        with Image.open(path) as im:
            assert im.size == (32, 32)
            assert im.mode == "RGB"

            array = np.asarray(im)

            assert array.shape == (32, 32, 3)
            assert array.dtype == np.uint8

    with open(folder / "metadata.json") as f:
        metadata = json.load(f)

    assert metadata["num_images"] == 20
    assert sum(metadata["class_counts"]) == 20
    assert metadata["class_counts"] == [2] * 10
    assert metadata["cfg_scale"] == 2.0

    print(f"{folder}: PASS")


@pytest.mark.exports
@pytest.mark.parametrize("mode", ["baseline", "blocks"])
def test_fid_export(mode):
    validate(Path("runs/fid_smoke") / mode)


if __name__ == "__main__":
    validate("runs/fid_smoke/baseline")
    validate("runs/fid_smoke/blocks")

    print("FID export validation: PASS")
