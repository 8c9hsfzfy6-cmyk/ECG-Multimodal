from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from timm.models.vision_transformer import Block

from .mae import RectangularViTEncoder


@dataclass(frozen=True)
class ReportTeacherConfig:
    vocab_size: int
    max_len: int = 256
    image_size: tuple[int, int] = (384, 672)
    patch_size: int = 16
    image_dim: int = 768
    image_depth: int = 12
    image_heads: int = 12
    decoder_dim: int = 512
    decoder_depth: int = 6
    decoder_heads: int = 8
    decoder_ffn: int = 2048
    parameter_dim: int = 256
    ecg_parameter_fields: int = 8
    demographic_fields: int = 2
    projection_dim: int = 128
    mim_dim: int = 512
    mim_depth: int = 8
    mim_heads: int = 16
    dropout: float = 0.1
    activation_checkpointing: bool = True


class ReportMAEViTEncoder(RectangularViTEncoder):
    """The formal MAE encoder with the report-teacher token interface."""

    def forward_tokens(
        self, image: torch.Tensor, keep: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.forward_visible(image, keep)


class FieldTokenizer(nn.Module):
    def __init__(self, fields: int, dim: int = 256) -> None:
        super().__init__()
        self.fields = int(fields)
        self.field = nn.Embedding(self.fields, dim)
        self.value = nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
        self.status = nn.Embedding(2, dim)
        layer = nn.TransformerEncoderLayer(
            dim, 8, 1024, 0.1, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(dim))

    def forward(
        self, values: torch.Tensor, missing: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if values.shape[1] != self.fields or missing.shape[1] != self.fields:
            raise ValueError(
                f"expected {self.fields} fields, got values={values.shape} missing={missing.shape}"
            )
        indices = torch.arange(self.fields, device=values.device)[None]
        tokens = (
            self.field(indices)
            + self.value(values.unsqueeze(-1))
            + self.status(missing.long())
        )
        safe_mask = missing.clone()
        all_missing = safe_mask.all(1)
        safe_mask[all_missing, 0] = False
        tokens = self.encoder(tokens, src_key_padding_mask=safe_mask)
        valid = (~missing).unsqueeze(-1)
        pooled = (tokens * valid).sum(1) / valid.sum(1).clamp_min(1)
        pooled[all_missing] = 0
        return tokens, pooled


class AuxiliaryTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, pad_index: int = 0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64, padding_idx=pad_index)
        self.gru = nn.GRU(64, 64, batch_first=True, bidirectional=True)

    def forward(
        self, ids: torch.Tensor, padding: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, _ = self.gru(self.embedding(ids))
        valid = (~padding).unsqueeze(-1)
        pooled = (tokens * valid).sum(1) / valid.sum(1).clamp_min(1)
        return tokens, pooled


class InteractionMatcher(nn.Module):
    def __init__(self, query_dim: int, image_dim: int) -> None:
        super().__init__()
        self.query = nn.Linear(query_dim, 256)
        self.image = nn.Linear(image_dim, 256)
        self.cross = nn.ModuleList(
            [nn.MultiheadAttention(256, 8, batch_first=True) for _ in range(2)]
        )
        # Preserve the historical matcher exactly: one LayerNorm module is
        # reused for the attention and FFN residual in each interaction block.
        self.norm = nn.ModuleList([nn.LayerNorm(256) for _ in range(2)])
        self.ffn = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256))
                for _ in range(2)
            ]
        )
        self.head = nn.Linear(256, 2)

    def forward(
        self,
        query: torch.Tensor,
        query_padding: torch.Tensor,
        image_patches: torch.Tensor,
    ) -> torch.Tensor:
        x, memory = self.query(query), self.image(image_patches)
        for attention, norm, ffn in zip(self.cross, self.norm, self.ffn, strict=True):
            update, _ = attention(
                x, memory, memory, key_padding_mask=None, need_weights=False
            )
            x = norm(x + update)
            x = norm(x + ffn(x))
        valid = (~query_padding).unsqueeze(-1)
        pooled = (x * valid).sum(1) / valid.sum(1).clamp_min(1)
        return self.head(pooled)


class MIMDecoder(nn.Module):
    def __init__(self, config: ReportTeacherConfig) -> None:
        super().__init__()
        self.embed = nn.Linear(config.image_dim, config.mim_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.mim_dim))
        patches = (
            config.image_size[0]
            // config.patch_size
            * (config.image_size[1] // config.patch_size)
        )
        self.pos = nn.Parameter(torch.zeros(1, patches + 1, config.mim_dim))
        self.blocks = nn.ModuleList(
            [
                Block(config.mim_dim, config.mim_heads, mlp_ratio=4, qkv_bias=True)
                for _ in range(config.mim_depth)
            ]
        )
        self.norm = nn.LayerNorm(config.mim_dim)
        self.pred = nn.Linear(config.mim_dim, config.patch_size * config.patch_size * 3)

    def forward(self, latent: torch.Tensor, restore: torch.Tensor) -> torch.Tensor:
        x = self.embed(latent)
        fill = self.mask_token.expand(x.shape[0], restore.shape[1] + 1 - x.shape[1], -1)
        patches = torch.cat((x[:, 1:], fill), 1)
        patches = torch.gather(
            patches, 1, restore.unsqueeze(-1).expand(-1, -1, patches.shape[-1])
        )
        x = torch.cat((x[:, :1], patches), 1) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.pred(self.norm(x))[:, 1:]


class ECGReportTeacher(nn.Module):
    """Joint training network. The full text encoder supplies auxiliary supervision only."""

    def __init__(self, config: ReportTeacherConfig, pad_index: int = 0) -> None:
        super().__init__()
        self.config = config
        self.pad_index = pad_index
        self.image_encoder = ReportMAEViTEncoder(
            config.image_size,
            config.patch_size,
            config.image_dim,
            config.image_depth,
            config.image_heads,
            activation_checkpointing=config.activation_checkpointing,
        )
        self.parameter_encoder = FieldTokenizer(
            config.ecg_parameter_fields, config.parameter_dim
        )
        self.demographic_encoder = FieldTokenizer(
            config.demographic_fields, config.parameter_dim
        )
        self.text_encoder = AuxiliaryTextEncoder(config.vocab_size, pad_index)
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.decoder_dim, padding_idx=pad_index
        )
        self.report_pos = nn.Parameter(
            torch.zeros(1, config.max_len, config.decoder_dim)
        )
        layer = nn.TransformerDecoderLayer(
            config.decoder_dim,
            config.decoder_heads,
            config.decoder_ffn,
            config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.report_decoder = nn.TransformerDecoder(
            layer, config.decoder_depth, norm=nn.LayerNorm(config.decoder_dim)
        )
        self.vocab_head = nn.Linear(config.decoder_dim, config.vocab_size)
        self.image_memory = nn.Linear(config.image_dim, config.decoder_dim)
        self.parameter_memory = nn.Linear(config.parameter_dim, config.decoder_dim)
        self.demographic_memory = nn.Linear(config.parameter_dim, config.decoder_dim)
        self.memory_type = nn.Embedding(3, config.decoder_dim)
        self.image_projector = nn.Linear(config.image_dim, config.projection_dim)
        self.parameter_projector = nn.Linear(
            config.parameter_dim, config.projection_dim
        )
        self.text_projector = nn.Linear(128, config.projection_dim)
        self.parameter_trunk = nn.Sequential(
            nn.Linear(config.image_dim, 256), nn.GELU()
        )
        self.parameter_heads = nn.ModuleList(
            [nn.Linear(256, 1) for _ in range(config.ecg_parameter_fields)]
        )
        self.it_matcher = InteractionMatcher(128, config.image_dim)
        self.ip_matcher = InteractionMatcher(config.parameter_dim, config.image_dim)
        self.mim_decoder = MIMDecoder(config)

    def report_logits(
        self,
        image_tokens: torch.Tensor,
        parameter_tokens: torch.Tensor,
        parameter_missing: torch.Tensor,
        demographic_tokens: torch.Tensor,
        demographic_missing: torch.Tensor,
        decoder_input: torch.Tensor,
    ) -> torch.Tensor:
        image_memory = self.image_memory(image_tokens) + self.memory_type.weight[0]
        parameter_memory = (
            self.parameter_memory(parameter_tokens) + self.memory_type.weight[1]
        )
        demographic_memory = (
            self.demographic_memory(demographic_tokens) + self.memory_type.weight[2]
        )
        memory = torch.cat((image_memory, parameter_memory, demographic_memory), 1)
        memory_padding = torch.cat(
            (
                torch.zeros(
                    image_tokens.shape[:2], dtype=torch.bool, device=image_tokens.device
                ),
                parameter_missing,
                demographic_missing,
            ),
            1,
        )
        target = (
            self.token_embedding(decoder_input)
            + self.report_pos[:, : decoder_input.shape[1]]
        )
        causal = torch.ones(
            (decoder_input.shape[1], decoder_input.shape[1]),
            dtype=torch.bool,
            device=decoder_input.device,
        ).triu(1)
        decoded = self.report_decoder(
            target,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=decoder_input.eq(self.pad_index),
            memory_key_padding_mask=memory_padding,
        )
        return self.vocab_head(decoded)

    def forward_core(
        self,
        image: torch.Tensor,
        ecg_parameters: torch.Tensor,
        ecg_missing: torch.Tensor,
        demographics: torch.Tensor,
        demographic_missing: torch.Tensor,
        decoder_input: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        image_tokens = self.image_encoder.forward_tokens(image)
        parameter_tokens, parameter_global = self.parameter_encoder(
            ecg_parameters, ecg_missing
        )
        demographic_tokens, demographic_global = self.demographic_encoder(
            demographics, demographic_missing
        )
        logits = self.report_logits(
            image_tokens,
            parameter_tokens,
            ecg_missing,
            demographic_tokens,
            demographic_missing,
            decoder_input,
        )
        return {
            "image_tokens": image_tokens,
            "parameter_tokens": parameter_tokens,
            "parameter_global": parameter_global,
            "demographic_tokens": demographic_tokens,
            "demographic_global": demographic_global,
            "logits": logits,
        }

    def predict_parameters(self, image_cls: torch.Tensor) -> torch.Tensor:
        hidden = self.parameter_trunk(image_cls)
        return torch.cat([head(hidden) for head in self.parameter_heads], 1)

    def patchify(self, image: torch.Tensor) -> torch.Tensor:
        p = self.config.patch_size
        n, c, h, w = image.shape
        x = image.reshape(n, c, h // p, p, w // p, p)
        return torch.einsum("nchpwq->nhwpqc", x).reshape(
            n, (h // p) * (w // p), p * p * c
        )

    def mim(
        self, normalized_image: torch.Tensor, raw_image: torch.Tensor, ratio: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, patches = normalized_image.shape[0], self.image_encoder.num_patches
        noise = torch.rand(batch, patches, device=normalized_image.device)
        shuffle = noise.argsort(1)
        restore = shuffle.argsort(1)
        keep_count = int(round(patches * (1 - ratio)))
        keep = shuffle[:, :keep_count]
        mask_shuffle = torch.ones(batch, patches, device=normalized_image.device)
        mask_shuffle[:, :keep_count] = 0
        mask = torch.gather(mask_shuffle, 1, restore)
        prediction = self.mim_decoder(
            self.image_encoder.forward_tokens(normalized_image, keep), restore
        )
        target = self.patchify(raw_image)
        target = (target - target.mean(-1, keepdim=True)) / torch.sqrt(
            target.var(-1, keepdim=True, unbiased=False) + 1e-6
        )
        loss = (
            (prediction - target).square().mean(-1) * mask
        ).sum() / mask.sum().clamp_min(1)
        return loss, mask
