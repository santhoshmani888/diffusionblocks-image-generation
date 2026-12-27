import pytest

import torch

from dblocks.data import get_cifar10_loader


@pytest.mark.integration
def test_data():
    loader = get_cifar10_loader(batch_size=8)

    images, labels = next(iter(loader))

    assert images.shape == (8, 3, 32, 32)
    assert labels.shape == (8,)
    assert images.min() >= -1.0
    assert images.max() <= 1.0

    print("Images:", images.shape)
    print("Labels:", labels.shape)
    print("Range:", images.min().item(), images.max().item())
    print("Mean:", images.mean().item())
    print("Std:", images.std().item())
    print("Data test: PASS")


if __name__ == "__main__":
    test_data()
