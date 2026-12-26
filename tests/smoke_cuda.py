"""Quick synthetic CUDA forward/backward/sampling check; no CIFAR-10 download.

Run: PYTHONPATH=src python tests/smoke_cuda.py
Requires an NVIDIA GPU and a CUDA-enabled PyTorch installation.
"""

import torch

from dblocks.blocks import DiffusionBlocks, DiffusionBlocksSamplingAdapter
from dblocks.dit import DiT
from dblocks.edm import EDMPreconditioner, edm_training_loss
from dblocks.sampler import sample_edm


def check(name, model, sampler):
    device = torch.device("cuda")
    model = model.to(device).train()
    images = torch.randn((1, 3, 32, 32), device=device)
    labels = torch.tensor([1], device=device)
    sigmas = torch.tensor([0.4], device=device)
    epsilon = torch.randn_like(images)

    active = model if name == "baseline" else model.denoisers[1]
    optimizer = torch.optim.AdamW(active.parameters(), lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    loss = edm_training_loss(active, images, labels, sigmas=sigmas, epsilon=epsilon)
    assert torch.isfinite(loss).item(), name
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    model.eval()
    sampler = sampler(model)
    with torch.inference_mode():
        generated = sample_edm(
            sampler,
            labels,
            num_steps=2,
            cfg_scale=2.0,
            schedule="karras",
        )
    assert generated.shape == (1, 3, 32, 32)
    assert torch.isfinite(generated).all().item()
    torch.cuda.synchronize()
    print(f"{name}: CUDA forward/backward/Euler + CFG PASS")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; run on an NVIDIA GPU with CUDA PyTorch")
    print("GPU:", torch.cuda.get_device_name(0))
    check("baseline", EDMPreconditioner(DiT()), lambda m: m)
    check("blocks", DiffusionBlocks(num_blocks=3, total_depth=12, gamma=0.05), DiffusionBlocksSamplingAdapter)
    print("CUDA smoke test: PASS")
