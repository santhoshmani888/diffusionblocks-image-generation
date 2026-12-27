
import torch
import math
from statistics import NormalDist


def get_edm_sigmas(
    num_steps: int = 50,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    device: torch.device | str = "cpu",
    schedule: str = "karras",
    p_mean: float = -1.2,
    p_std: float = 1.2,
) -> torch.Tensor:
    """Return num_steps positive sigmas, then a terminal zero."""

    if num_steps < 2:
        raise ValueError("num_steps must be >= 2")

    if not 0 < sigma_min < sigma_max:
        raise ValueError("Invalid sigma range")

    if schedule == "karras":
        ramp = torch.linspace(
            0, 1, num_steps, device=device
        )

        sigmas = (
            sigma_max ** (1 / rho)
            + ramp * (
                sigma_min ** (1 / rho)
                - sigma_max ** (1 / rho)
            )
        ) ** rho

    elif schedule == "quantile":
        normal = NormalDist(mu=p_mean, sigma=p_std)

        q_min = normal.cdf(math.log(sigma_min))
        q_max = normal.cdf(math.log(sigma_max))

        # Compute quantiles in Python float64 precision.
        values = []

        for i in range(num_steps):
            fraction = i / (num_steps - 1)

            # Descending probability quantiles:
            # high noise -> low noise.
            q = q_max + fraction * (q_min - q_max)

            values.append(
                math.exp(normal.inv_cdf(q))
            )

        sigmas = torch.tensor(
            values,
            dtype=torch.float32,
            device=device,
        )

    else:
        raise ValueError(
            f"Unknown schedule: {schedule}"
        )

    # Avoid float32 endpoint drift during block routing.
    sigmas[0] = sigma_max
    sigmas[-1] = sigma_min

    return torch.cat([
        sigmas,
        sigmas.new_zeros(1),
    ])




def euler_step(
    z: torch.Tensor,
    denoised: torch.Tensor,
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
) -> torch.Tensor:
    """One deterministic EDM probability-flow Euler step."""

    direction = (z - denoised) / sigma

    return z + (sigma_next - sigma) * direction


def guided_denoise(
    denoiser,
    z: torch.Tensor,
    sigma: torch.Tensor,
    labels: torch.Tensor,
    cfg_scale: float = 2.0,
    uncond_label: int = 10,
) -> torch.Tensor:
    """Apply classifier-free guidance to EDM denoised outputs."""

    # s=1 corresponds to ordinary conditional denoising.
    if cfg_scale == 1.0:
        return denoiser(z, sigma, labels)

    unconditional_labels = torch.full_like(
        labels, uncond_label
    )

    if cfg_scale == 0.0:
        return denoiser(z, sigma, unconditional_labels)

    denoised_cond = denoiser(z, sigma, labels)

    denoised_uncond = denoiser(
        z, sigma, unconditional_labels
    )

    return (
        denoised_uncond
        + cfg_scale * (denoised_cond - denoised_uncond)
    )



@torch.no_grad()
def sample_edm(
    denoiser,
    labels: torch.Tensor,
    num_steps: int = 50,
    image_shape: tuple[int, int, int] = (3, 32, 32),
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    cfg_scale: float = 1.0,
    uncond_label: int = 10,
    schedule: str = "karras",
    *,
    initial_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample images using deterministic Euler integration.

    Optional initial_noise is unscaled N(0, I), with shape (N, C, H, W).
    The denoiser must accept (noisy_images, sigma, labels).
    """

    device = labels.device
    batch_size = labels.shape[0]

    sigmas = get_edm_sigmas(
        num_steps=num_steps,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        rho=rho,
        device=device,
        schedule=schedule,
    )

    shape = (batch_size, *image_shape)
    if initial_noise is None:
        initial_noise = torch.randn(shape, device=device)
    elif initial_noise.shape != shape or not initial_noise.is_floating_point():
        raise ValueError(f"Expected floating-point initial_noise of shape {shape}")
    z = initial_noise.to(device=device, dtype=sigmas.dtype) * sigmas[0]

    # Restore caller's training mode afterward.
    was_training = denoiser.training
    denoiser.eval()

    try:
        for i in range(len(sigmas) - 1):
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1]

            batch_sigma = sigma.expand(batch_size)

            denoised = guided_denoise(
                            denoiser,
                            z,
                            batch_sigma,
                            labels,
                            cfg_scale=cfg_scale,
                            uncond_label=uncond_label,
                        )

            z = euler_step(
                z,
                denoised,
                sigma,
                sigma_next,
            )
    finally:
        denoiser.train(was_training)

    return z
