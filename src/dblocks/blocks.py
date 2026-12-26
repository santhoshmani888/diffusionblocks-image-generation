
import random

import torch
from torch import nn

from dblocks.dit import DiT
from dblocks.edm import EDMPreconditioner, edm_training_loss
from dblocks.noise import (
    SIGMA_MIN,
    SIGMA_MAX,
    equal_probability_boundaries,
    sample_truncated_lognormal,
)


class DiffusionBlocksSamplingAdapter(nn.Module):
    """
    Expose DiffusionBlocks as a standard EDM denoiser.

    The existing Euler sampler expects:
        denoiser(z, sigma, labels)

    This adapter selects the appropriate block
    from the current noise level.
    """

    def __init__(self, blocks: nn.Module):
        super().__init__()
        self.blocks = blocks

    def forward(
        self,
        z: torch.Tensor,
        sigma: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:

        if sigma.ndim != 1:
            raise ValueError("Expected sigma shape [B]")

        if sigma.shape[0] != z.shape[0]:
            raise ValueError("Sigma/image batch mismatch")

        # Our Euler sampler uses a common noise level
        # for every example at each sampling step.
        if not torch.allclose(
            sigma, sigma[:1].expand_as(sigma)
        ):
            raise ValueError(
                "Sampling requires a common sigma per batch"
            )


        sigma_value = float(sigma[0].item())

        # Allow small numerical differences at the boundaries.
        tolerance = 1e-6 * max(1.0, abs(sigma_value))

        if not (
            SIGMA_MIN - tolerance
            <= sigma_value
            <= SIGMA_MAX + tolerance
        ):
            raise ValueError(
                f"Sigma {sigma_value:.10f} outside "
                f"[{SIGMA_MIN}, {SIGMA_MAX}]"
            )

        # Clamp only the value used for block selection.
        # Do not modify the actual sigma passed to the denoiser.
        routing_sigma = min(
            max(sigma_value, SIGMA_MIN),
            SIGMA_MAX,
        )

        block_idx = self.blocks.select_block(routing_sigma)


        return self.blocks(
            z,
            sigma,
            labels,
            block_idx=block_idx,
        )


class DiffusionBlocks(nn.Module):
    """
    Three independent DiT denoisers.

    Block 0: high noise
    Block 1: medium noise
    Block 2: low noise

    Each block has its own trainable parameters.
    """

    def __init__(
        self,
        num_blocks: int = 3,
        total_depth: int = 12,
        gamma: float = 0.05,
    ):
        super().__init__()

        if total_depth % num_blocks != 0:
            raise ValueError(
                "Depth must be divisible by num_blocks"
            )

        if gamma < 0:
            raise ValueError("gamma must be non-negative")

        self.num_blocks = num_blocks
        self.gamma = gamma

        layers_per_block = total_depth // num_blocks

        # Ascending sigma boundaries.
        bounds = equal_probability_boundaries(num_blocks)

        # Reverse into high-to-low order.
        self.intervals = list(
            zip(bounds[:-1], bounds[1:])
        )[::-1]

        # Each block is an independent denoiser.
        self.denoisers = nn.ModuleList([
            EDMPreconditioner(
                DiT(
                    image_size=32,
                    patch_size=2,
                    hidden_size=384,
                    depth=layers_per_block,
                    num_heads=6,
                    num_classes=10,
                    class_dropout_prob=0.1,
                )
            )
            for _ in range(num_blocks)
        ])

    def training_interval(self, block_idx: int):
        """Return gamma-expanded sigma interval."""

        low, high = self.intervals[block_idx]

        alpha = (high / low) ** self.gamma

        expanded_low = max(
            SIGMA_MIN, low / alpha
        )

        expanded_high = min(
            SIGMA_MAX, high * alpha
        )

        return expanded_low, expanded_high

    def sample_block_sigmas(
        self,
        block_idx: int,
        batch_size: int,
        device,
    ):
        low, high = self.training_interval(block_idx)

        return sample_truncated_lognormal(
            batch_size=batch_size,
            sigma_min=low,
            sigma_max=high,
            device=device,
        )

    def select_block(self, sigma: float) -> int:
        """Map a scalar sigma to its nominal block."""

        for idx, (low, high) in enumerate(self.intervals):
            if low <= sigma <= high:
                return idx

        raise ValueError(
            f"Sigma {sigma} outside supported range"
        )

    def forward(
        self,
        z: torch.Tensor,
        sigma: torch.Tensor,
        labels: torch.Tensor,
        block_idx: int,
    ):
        """Execute only the requested denoiser."""

        return self.denoisers[block_idx](
            z, sigma, labels
        )

    def training_loss(
        self,
        clean_images: torch.Tensor,
        labels: torch.Tensor,
        block_idx: int | None = None,
    ):
        """
        Train exactly one block per update.

        Returns:
            loss, selected_block_index
        """

        if block_idx is None:
            block_idx = random.randrange(self.num_blocks)

        sigmas = self.sample_block_sigmas(
            block_idx=block_idx,
            batch_size=clean_images.shape[0],
            device=clean_images.device,
        )

        denoiser = self.denoisers[block_idx]

        loss = edm_training_loss(
            denoiser,
            clean_images,
            labels,
            sigmas=sigmas,
        )

        return loss, block_idx
