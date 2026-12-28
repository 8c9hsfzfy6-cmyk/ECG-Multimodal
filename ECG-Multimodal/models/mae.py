from __future__ import annotations

import hashlib
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from timm.layers import PatchEmbed
from timm.models.vision_transformer import Block


def _stable_seed(seed: int, epoch: int, sample_id: str) -> int:
    payload = f"{seed}|{epoch}|{sample_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


def deterministic_patch_order(
    sample_ids: Sequence[str],
    num_patches: int,
    seed: int,
    epoch: int,
    device: torch.device,
) -> torch.Tensor:
    """Return stable per-sample patch permutations.

    Using the same seed/epoch/sample id makes masks nested across ratios: each
    ratio selects a prefix of exactly the same random ordering.
    """
    rows = []
    for sample_id in sample_ids:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_stable_seed(seed, epoch, str(sample_id)))
        rows.append(torch.randperm(num_patches, generator=generator))
    return torch.stack(rows).to(device=device, non_blocking=True)


class RectangularViTEncoder(nn.Module):
    def __init__(
        self,
        image_size: tuple[int, int],
        patch_size: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.image_size = tuple(image_size)
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.activation_checkpointing = bool(activation_checkpointing)
        self.patch_embed = PatchEmbed(
            img_size=self.image_size,
            patch_size=self.patch_size,
            in_chans=3,
            embed_dim=self.embed_dim,
            strict_img_size=True,
        )
        self.grid_size = tuple(self.patch_embed.grid_size)
        self.num_patches = int(self.patch_embed.num_patches)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, self.embed_dim)
        )
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=self.embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    norm_layer=nn.LayerNorm,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)
        self.apply(self._init_module)

    @staticmethod
    def _init_module(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _run_blocks(self, tokens: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                tokens = checkpoint(block, tokens, use_reentrant=False)
            else:
                tokens = block(tokens)
        return self.norm(tokens)

    def forward_visible(
        self, images: torch.Tensor, keep_indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        tokens = self.patch_embed(images) + self.pos_embed[:, 1:, :]
        if keep_indices is not None:
            tokens = torch.gather(
                tokens, 1, keep_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            )
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(
            images.shape[0], -1, -1
        )
        return self._run_blocks(torch.cat([cls, tokens], dim=1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_visible(images)[:, 0]


class BaseMAE(nn.Module):
    """Rectangular ViT-B/16 with deterministic per-sample masks."""

    def __init__(
        self,
        image_size: tuple[int, int] = (256, 448),
        patch_size: int = 16,
        decoder_embed_dim: int = 512,
        decoder_depth: int = 8,
        decoder_num_heads: int = 16,
        norm_pix_loss: bool = True,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        spec = dict(embed_dim=768, depth=12, num_heads=12)
        self.image_size = tuple(image_size)
        self.patch_size = int(patch_size)
        self.norm_pix_loss = bool(norm_pix_loss)
        self.encoder = RectangularViTEncoder(
            self.image_size,
            self.patch_size,
            spec["embed_dim"],
            spec["depth"],
            spec["num_heads"],
            activation_checkpointing=activation_checkpointing,
        )
        self.decoder_embed = nn.Linear(spec["embed_dim"], decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, self.encoder.num_patches + 1, decoder_embed_dim)
        )
        self.decoder_blocks = nn.ModuleList(
            [
                Block(
                    dim=decoder_embed_dim,
                    num_heads=decoder_num_heads,
                    mlp_ratio=4.0,
                    qkv_bias=True,
                    norm_layer=nn.LayerNorm,
                )
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size * patch_size * 3)
        self.activation_checkpointing = bool(activation_checkpointing)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        self.decoder_embed.apply(RectangularViTEncoder._init_module)
        self.decoder_blocks.apply(RectangularViTEncoder._init_module)
        self.decoder_norm.apply(RectangularViTEncoder._init_module)
        self.decoder_pred.apply(RectangularViTEncoder._init_module)

    def patchify(self, images: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        n, c, h, w = images.shape
        if (h, w) != self.image_size or h % p or w % p:
            raise ValueError(
                f"expected [N,3,{self.image_size[0]},{self.image_size[1]}]"
            )
        x = images.reshape(n, c, h // p, p, w // p, p)
        return torch.einsum("nchpwq->nhwpqc", x).reshape(
            n, (h // p) * (w // p), p * p * c
        )

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        gh, gw = self.encoder.grid_size
        n = patches.shape[0]
        x = patches.reshape(n, gh, gw, p, p, 3)
        return torch.einsum("nhwpqc->nchpwq", x).reshape(n, 3, gh * p, gw * p)

    def build_mask(
        self,
        sample_ids: Sequence[str],
        mask_ratio: float,
        seed: int,
        epoch: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError("mask_ratio must be strictly between 0 and 1")
        order = deterministic_patch_order(
            sample_ids, self.encoder.num_patches, seed, epoch, device
        )
        keep_count = int(round(self.encoder.num_patches * (1.0 - mask_ratio)))
        keep = order[:, :keep_count]
        restore = torch.argsort(order, dim=1)
        mask_shuffled = torch.ones_like(order, dtype=torch.float32)
        mask_shuffled[:, :keep_count] = 0.0
        mask = torch.gather(mask_shuffled, 1, restore)
        return keep, restore, mask

    def forward_decoder(
        self, latent: torch.Tensor, restore: torch.Tensor
    ) -> torch.Tensor:
        x = self.decoder_embed(latent)
        missing = restore.shape[1] + 1 - x.shape[1]
        fill = self.mask_token.expand(x.shape[0], missing, -1)
        patches = torch.cat([x[:, 1:], fill], dim=1)
        patches = torch.gather(
            patches, 1, restore.unsqueeze(-1).expand(-1, -1, patches.shape[-1])
        )
        x = torch.cat([x[:, :1], patches], dim=1) + self.decoder_pos_embed
        for block in self.decoder_blocks:
            if (
                self.activation_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.decoder_pred(self.decoder_norm(x))[:, 1:]

    def reconstruction_loss(
        self, images: torch.Tensor, prediction: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        target = self.patchify(images)
        if self.norm_pix_loss:
            target = (target - target.mean(dim=-1, keepdim=True)) / torch.sqrt(
                target.var(dim=-1, keepdim=True, unbiased=False) + 1e-6
            )
        per_patch = (prediction - target).square().mean(dim=-1)
        return (per_patch * mask).sum() / mask.sum().clamp_min(1.0)

    def forward(
        self,
        images: torch.Tensor,
        sample_ids: Sequence[str],
        mask_ratio: float,
        seed: int,
        epoch: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        keep, restore, mask = self.build_mask(
            sample_ids, mask_ratio, seed, epoch, images.device
        )
        latent = self.encoder.forward_visible(images, keep)
        prediction = self.forward_decoder(latent, restore)
        return self.reconstruction_loss(images, prediction, mask), prediction, mask


def interpolate_position_embedding(
    pos_embed: torch.Tensor, source_grid: tuple[int, int], target_grid: tuple[int, int]
) -> torch.Tensor:
    if source_grid == target_grid:
        return pos_embed
    cls, patches = pos_embed[:, :1], pos_embed[:, 1:]
    patches = patches.reshape(1, source_grid[0], source_grid[1], -1).permute(0, 3, 1, 2)
    patches = F.interpolate(
        patches, size=target_grid, mode="bicubic", align_corners=False
    )
    patches = patches.permute(0, 2, 3, 1).reshape(
        1, target_grid[0] * target_grid[1], -1
    )
    return torch.cat([cls, patches], dim=1)


class SmallMAE(nn.Module):
    """ViT-S/16 pretraining with random masks and a four-layer decoder."""

    def __init__(
        self,
        image_size: tuple[int, int] = (256, 448),
        patch_size: int = 16,
        in_channels: int = 3,
        encoder_dim: int = 384,
        encoder_depth: int = 12,
        encoder_heads: int = 6,
        decoder_dim: int = 256,
        decoder_depth: int = 4,
        decoder_heads: int = 8,
        mlp_ratio: float = 4.0,
        norm_pix_loss: bool = True,
    ):
        super().__init__()

        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.norm_pix_loss = norm_pix_loss

        self.patch_embed = PatchEmbed(
            img_size=image_size,
            patch_size=patch_size,
            in_chans=in_channels,
            embed_dim=encoder_dim,
        )

        self.grid_size = self.patch_embed.grid_size
        self.num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        self.encoder_pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, encoder_dim)
        )

        self.encoder_blocks = nn.ModuleList(
            [
                Block(
                    dim=encoder_dim,
                    num_heads=encoder_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    norm_layer=nn.LayerNorm,
                )
                for _ in range(encoder_depth)
            ]
        )
        self.encoder_norm = nn.LayerNorm(encoder_dim)

        self.decoder_embed = nn.Linear(
            encoder_dim,
            decoder_dim,
        )

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, decoder_dim)
        )

        self.decoder_blocks = nn.ModuleList(
            [
                Block(
                    dim=decoder_dim,
                    num_heads=decoder_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    norm_layer=nn.LayerNorm,
                )
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(decoder_dim)

        patch_output_dim = patch_size * patch_size * in_channels
        self.decoder_prediction = nn.Linear(
            decoder_dim,
            patch_output_dim,
        )

        self.initialize_weights()

    def initialize_weights(self):
        nn.init.trunc_normal_(
            self.encoder_pos_embed,
            std=0.02,
        )
        nn.init.trunc_normal_(
            self.decoder_pos_embed,
            std=0.02,
        )
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

        self.apply(self._initialize_module)

    @staticmethod
    def _initialize_module(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)

            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1)

    def patchify(self, images: torch.Tensor) -> torch.Tensor:
        patch_size = self.patch_size

        batch_size, channels, height, width = images.shape

        if height % patch_size != 0:
            raise ValueError("Height must be divisible by patch size")

        if width % patch_size != 0:
            raise ValueError("Width must be divisible by patch size")

        grid_height = height // patch_size
        grid_width = width // patch_size

        patches = images.reshape(
            batch_size,
            channels,
            grid_height,
            patch_size,
            grid_width,
            patch_size,
        )

        patches = torch.einsum(
            "nchpwq->nhwpqc",
            patches,
        )

        patches = patches.reshape(
            batch_size,
            grid_height * grid_width,
            patch_size * patch_size * channels,
        )

        return patches

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        patch_size = self.patch_size
        grid_height, grid_width = self.grid_size

        batch_size = patches.shape[0]

        images = patches.reshape(
            batch_size,
            grid_height,
            grid_width,
            patch_size,
            patch_size,
            self.in_channels,
        )

        images = torch.einsum(
            "nhwpqc->nchpwq",
            images,
        )

        images = images.reshape(
            batch_size,
            self.in_channels,
            grid_height * patch_size,
            grid_width * patch_size,
        )

        return images

    @staticmethod
    def random_masking(
        tokens: torch.Tensor,
        mask_ratio: float,
    ):
        batch_size, token_count, embedding_dim = tokens.shape

        mask_ratio = float(mask_ratio)

        if not 0.0 <= mask_ratio <= 1.0:
            raise ValueError("Expected mask ratio in [0, 1], " f"received {mask_ratio}")

        if mask_ratio == 0.0:
            mask = torch.zeros(
                batch_size,
                token_count,
                device=tokens.device,
            )
            restore_indices = (
                torch.arange(
                    token_count,
                    device=tokens.device,
                )
                .unsqueeze(0)
                .expand(batch_size, -1)
            )

            return tokens, mask, restore_indices

        keep_count = int(token_count * (1 - mask_ratio))

        noise = torch.rand(
            batch_size,
            token_count,
            device=tokens.device,
        )

        shuffled_indices = torch.argsort(noise, dim=1)
        restore_indices = torch.argsort(
            shuffled_indices,
            dim=1,
        )

        keep_indices = shuffled_indices[:, :keep_count]

        visible_tokens = torch.gather(
            tokens,
            dim=1,
            index=keep_indices.unsqueeze(-1).expand(
                -1,
                -1,
                embedding_dim,
            ),
        )

        mask = torch.ones(
            batch_size,
            token_count,
            device=tokens.device,
        )
        mask[:, :keep_count] = 0

        mask = torch.gather(
            mask,
            dim=1,
            index=restore_indices,
        )

        return visible_tokens, mask, restore_indices

    def forward_encoder(
        self,
        images: torch.Tensor,
        mask_ratio: float,
    ):
        tokens = self.patch_embed(images)

        tokens = tokens + self.encoder_pos_embed[:, 1:, :]

        tokens, mask, restore_indices = self.random_masking(
            tokens,
            mask_ratio,
        )

        cls_token = self.cls_token + self.encoder_pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(
            images.shape[0],
            -1,
            -1,
        )

        tokens = torch.cat(
            [cls_tokens, tokens],
            dim=1,
        )

        for block in self.encoder_blocks:
            tokens = block(tokens)

        tokens = self.encoder_norm(tokens)

        return tokens, mask, restore_indices

    def forward_decoder(
        self,
        encoded_tokens: torch.Tensor,
        restore_indices: torch.Tensor,
    ):
        tokens = self.decoder_embed(encoded_tokens)

        missing_count = restore_indices.shape[1] + 1 - tokens.shape[1]

        mask_tokens = self.mask_token.repeat(
            tokens.shape[0],
            missing_count,
            1,
        )

        restored_tokens = torch.cat(
            [tokens[:, 1:, :], mask_tokens],
            dim=1,
        )

        restored_tokens = torch.gather(
            restored_tokens,
            dim=1,
            index=restore_indices.unsqueeze(-1).expand(
                -1,
                -1,
                restored_tokens.shape[2],
            ),
        )

        tokens = torch.cat(
            [tokens[:, :1, :], restored_tokens],
            dim=1,
        )

        tokens = tokens + self.decoder_pos_embed

        for block in self.decoder_blocks:
            tokens = block(tokens)

        tokens = self.decoder_norm(tokens)
        prediction = self.decoder_prediction(tokens)

        # Remove the class token.
        prediction = prediction[:, 1:, :]

        return prediction

    def forward_loss(
        self,
        images: torch.Tensor,
        prediction: torch.Tensor,
        mask: torch.Tensor,
    ):
        target = self.patchify(images)

        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            variance = target.var(
                dim=-1,
                keepdim=True,
                unbiased=False,
            )

            target = (target - mean) / torch.sqrt(variance + 1e-6)

        loss = (prediction - target) ** 2
        loss = loss.mean(dim=-1)

        masked_loss = (loss * mask).sum() / mask.sum().clamp_min(1)

        return masked_loss

    def forward(
        self,
        images: torch.Tensor,
        mask_ratio: float = 0.75,
    ):
        encoded_tokens, mask, restore_indices = self.forward_encoder(
            images,
            mask_ratio,
        )

        prediction = self.forward_decoder(
            encoded_tokens,
            restore_indices,
        )

        loss = self.forward_loss(
            images,
            prediction,
            mask,
        )

        return loss, prediction, mask


def transfer_encoder(model, encoder):
    """Transfer only the pretrained encoder. Keep CLS during grid interpolation."""
    small = isinstance(model, SmallMAE)
    state = model.state_dict() if small else model.encoder.state_dict()
    source = model.patch_embed if small else model.encoder.patch_embed
    mapped = {}
    for key in encoder.state_dict():
        name = key
        if small and key.startswith(("pos_embed", "blocks.", "norm.")):
            name = "encoder_" + key
        mapped[key] = state[name]
    mapped["pos_embed"] = interpolate_position_embedding(
        mapped["pos_embed"], source.grid_size, encoder.grid_size
    )
    encoder.load_state_dict(mapped, strict=True)
