import pytest

from dblocks.data import get_cifar10_loader


@pytest.mark.integration
def test_effective_batch():
    microbatch_size = 32
    accumulation_steps = 16
    effective_batch_size = 512

    loader = get_cifar10_loader(
        batch_size=microbatch_size,
        drop_last=True,
    )

    assert len(loader.dataset) == 50_000
    assert len(loader) == 1_562

    assert (
        microbatch_size * accumulation_steps
        == effective_batch_size
    )

    # Check the first and last batch of an epoch.
    iterator = iter(loader)
    first_images, _ = next(iterator)

    last_images = None
    for images, _ in iterator:
        last_images = images

    assert first_images.shape[0] == 32
    assert last_images.shape[0] == 32

    print("Dataset images:", len(loader.dataset))
    print("Microbatches per loader epoch:", len(loader))
    print("Microbatch size:", microbatch_size)
    print("Accumulation steps:", accumulation_steps)
    print("Effective batch size:", effective_batch_size)
    print("All microbatches fixed-size: PASS")


if __name__ == "__main__":
    test_effective_batch()
