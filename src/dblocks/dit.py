
import torch
from torch import nn
import torch.nn.functional as F

import math


class PatchEmbed(nn.Module):
    """Convert images into a sequence of patch tokens."""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 2,
        in_channels: int = 3,
        hidden_size: int = 384,
    ):
        super().__init__()

        assert image_size % patch_size == 0

        self.num_patches = (image_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_channels,
            hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x





def modulate(x, shift, scale):
    """Adaptive normalization modulation."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int = 384,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(
            hidden_size, elementwise_affine=False, eps=1e-6
        )

        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.0,
        )

        self.norm2 = nn.LayerNorm(
            hidden_size, elementwise_affine=False, eps=1e-6
        )

        mlp_hidden_dim = int(hidden_size * mlp_ratio)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size),
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size),
        )

        # AdaLN-Zero initialization
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self, x, c):
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN_modulation(c).chunk(6, dim=1)

        # Attention branch
        attn_input = modulate(
            self.norm1(x), shift_msa, scale_msa
        )

        attn_output, _ = self.attn(
            attn_input,
            attn_input,
            attn_input,
            need_weights=False,
        )

        x = x + gate_msa.unsqueeze(1) * attn_output

        # MLP branch
        mlp_input = modulate(
            self.norm2(x), shift_mlp, scale_mlp
        )

        x = x + gate_mlp.unsqueeze(1) * self.mlp(mlp_input)

        return x



class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size=384, frequency_dim=256):
        super().__init__()
        self.frequency_dim = frequency_dim

        self.mlp = nn.Sequential(
            nn.Linear(frequency_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t):
        half = self.frequency_dim // 2

        freqs = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / half
        )

        args = t.float()[:, None] * freqs[None]

        embedding = torch.cat(
            [torch.cos(args), torch.sin(args)], dim=-1
        )

        return self.mlp(embedding)


class LabelEmbedder(nn.Module):
    def __init__(self, num_classes=10, hidden_size=384, dropout_prob=0.1):
        super().__init__()

        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

        # Extra embedding for unconditional generation.
        self.embedding = nn.Embedding(
            num_classes + 1, hidden_size
        )

    def forward(self, labels):
        if self.training and self.dropout_prob > 0:
            drop_mask = (
                torch.rand(labels.shape, device=labels.device)
                < self.dropout_prob
            )

            labels = torch.where(
                drop_mask,
                torch.full_like(labels, self.num_classes),
                labels,
            )

        return self.embedding(labels)


def get_2d_sincos_pos_embed(hidden_size, grid_size):
    """Fixed 2D sine/cosine positional embeddings."""

    assert hidden_size % 4 == 0

    grid_y, grid_x = torch.meshgrid(
        torch.arange(grid_size, dtype=torch.float32),
        torch.arange(grid_size, dtype=torch.float32),
        indexing="ij",
    )

    quarter_dim = hidden_size // 4

    omega = torch.exp(
        -math.log(10000)
        * torch.arange(quarter_dim, dtype=torch.float32)
        / quarter_dim
    )

    x = grid_x.reshape(-1, 1) * omega
    y = grid_y.reshape(-1, 1) * omega

    return torch.cat(
        [
            torch.sin(x),
            torch.cos(x),
            torch.sin(y),
            torch.cos(y),
        ],
        dim=-1,
    ).unsqueeze(0)


class FinalLayer(nn.Module):
    def __init__(self, hidden_size=384, patch_size=2, out_channels=3):
        super().__init__()

        self.norm = nn.LayerNorm(
            hidden_size, elementwise_affine=False, eps=1e-6
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size),
        )

        self.linear = nn.Linear(
            hidden_size,
            patch_size * patch_size * out_channels,
        )

        # DiT-style zero initialization.
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)

        x = modulate(self.norm(x), shift, scale)

        return self.linear(x)


class DiT(nn.Module):
    def __init__(
        self,
        image_size=32,
        patch_size=2,
        in_channels=3,
        hidden_size=384,
        depth=12,
        num_heads=6,
        num_classes=10,
        class_dropout_prob=0.1,
    ):
        super().__init__()

        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.hidden_size = hidden_size

        self.patch_embed = PatchEmbed(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            hidden_size=hidden_size,
        )

        grid_size = image_size // patch_size

        self.register_buffer(
            "pos_embed",
            get_2d_sincos_pos_embed(hidden_size, grid_size),
            persistent=False,
        )

        self.t_embedder = TimestepEmbedder(hidden_size)

        self.y_embedder = LabelEmbedder(
            num_classes=num_classes,
            hidden_size=hidden_size,
            dropout_prob=class_dropout_prob,
        )

        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                )
                for _ in range(depth)
            ]
        )

        self.final_layer = FinalLayer(
            hidden_size=hidden_size,
            patch_size=patch_size,
            out_channels=in_channels,
        )

    def unpatchify(self, tokens):
        batch_size, num_tokens, patch_dim = tokens.shape
        p = self.patch_size
        c = self.in_channels
        h = w = self.image_size // p

        assert num_tokens == h * w
        assert patch_dim == p * p * c

        x = tokens.reshape(batch_size, h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        x = x.reshape(batch_size, c, h * p, w * p)

        return x

    def forward(self, x, t, y):
        tokens = self.patch_embed(x) + self.pos_embed

        c = self.t_embedder(t) + self.y_embedder(y)

        for block in self.blocks:
            tokens = block(tokens, c)

        tokens = self.final_layer(tokens, c)

        return self.unpatchify(tokens)
