
import math

import torch
from torch import nn


class EDMPreconditioner(nn.Module):
    """
    Wrap a neural network F to produce an EDM denoiser D.

    Network signature:
        F(noisy_images, noise_embedding, labels)

    Inputs:
        z:      [B, 3, H, W] noisy images
        sigma:  [B] positive noise levels
        labels: [B] class indices

    Output:
        [B, 3, H, W] denoised image estimate
    """

    def __init__(self, model: nn.Module, sigma_data: float = 0.5):
        super().__init__()

        self.model = model
        self.sigma_data = sigma_data

    def forward(
        self,
        z: torch.Tensor,
        sigma: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:

        sigma = sigma.to(device=z.device, dtype=z.dtype).reshape(-1)

        if sigma.shape[0] != z.shape[0]:
            raise ValueError("Sigma batch size must match image batch size")

        sigma_data = self.sigma_data
        sigma_sq = sigma.square()
        data_sq = sigma_data**2

        c_skip = data_sq / (sigma_sq + data_sq)

        c_out = (
            sigma * sigma_data
            / torch.sqrt(sigma_sq + data_sq)
        )

        c_in = torch.rsqrt(sigma_sq + data_sq)

        c_noise = 0.25 * torch.log(sigma)

        def expand(v):
            return v[:, None, None, None]

        model_output = self.model(
            expand(c_in) * z,
            c_noise,
            labels,
        )

        denoised = (
            expand(c_skip) * z
            + expand(c_out) * model_output
        )

        return denoised



def edm_training_loss(
    denoiser: EDMPreconditioner,
    clean_images: torch.Tensor,
    labels: torch.Tensor,
    p_mean: float = -1.2,
    p_std: float = 1.2,
    sigmas: torch.Tensor | None = None,
    epsilon: torch.Tensor | None = None,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Weighted EDM denoising loss. Use reduction="none" for per-image values.

    If sigmas is None:
        Sample noise levels internally (baseline behaviour).

    If sigmas is provided:
        Use externally sampled noise levels (DiffusionBlocks).

    epsilon may be supplied for deterministic tests.
    """

    batch_size = clean_images.shape[0]

    if sigmas is None:
        log_sigma = (
            torch.randn(
                batch_size,
                device=clean_images.device,
                dtype=clean_images.dtype,
            ) * p_std + p_mean
        )
        sigmas = log_sigma.exp()
    else:
        sigmas = sigmas.to(
            device=clean_images.device,
            dtype=clean_images.dtype,
        ).reshape(-1)

    if sigmas.shape != (batch_size,):
        raise ValueError("Expected one sigma per image")

    if not torch.isfinite(sigmas).all() or (sigmas <= 0).any():
        raise ValueError("Sigmas must be positive and finite")

    if epsilon is None:
        epsilon = torch.randn_like(clean_images)
    else:
        if epsilon.shape != clean_images.shape:
            raise ValueError("Epsilon shape mismatch")
        epsilon = epsilon.to(clean_images)

    noisy_images = (
        clean_images
        + sigmas[:, None, None, None] * epsilon
    )

    prediction = denoiser(
        noisy_images,
        sigmas,
        labels,
    )

    sigma_data = denoiser.sigma_data

    weights = (
        (sigmas.square() + sigma_data**2)
        / (sigmas * sigma_data).square()
    )

    mse_per_sample = (
        (prediction - clean_images)
        .square()
        .flatten(1)
        .mean(dim=1)
    )

    losses = weights * mse_per_sample
    if reduction == "none":
        return losses
    if reduction == "mean":
        return losses.mean()
    raise ValueError("reduction must be 'none' or 'mean'")
