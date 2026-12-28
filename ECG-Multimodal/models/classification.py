"""Image-only classification. The adaptation layer is never deployed."""

import math
import torch
from torch import nn
from .mae import RectangularViTEncoder
from losses import masked_bce_components, bernoulli_kl_sum, feature_cosine_sum


class ImageClassifier(nn.Module):
    def __init__(self, student=False):
        super().__init__()
        width, heads = (384, 6) if student else (768, 12)
        self.encoder = RectangularViTEncoder(
            (384, 672), 16, width, 12, heads, activation_checkpointing=True
        )
        self.head = nn.Linear(width, 12)

    def forward(self, image):
        """Pool normalized patches after removing CLS. Return logits and pooled features."""
        features = self.encoder.forward_visible(image)[:, 1:, :].mean(dim=1)
        return self.head(features), features

    @torch.no_grad()
    def initialize_teacher(self, joint, probe, mean, std):
        """Fold training feature standardization into the linear probe."""
        if torch.any(std <= 0):
            raise ValueError("Expected positive feature scales")
        self.encoder.load_state_dict(joint.image_encoder.state_dict(), strict=True)
        weight = probe["weight"].float()
        self.head.load_state_dict(
            dict(
                weight=weight / std.unsqueeze(0),
                bias=probe["bias"].float()
                - (weight * (mean / std).unsqueeze(0)).sum(dim=1),
            ),
            strict=True,
        )


class Distillation(nn.Module):
    def __init__(self, config, report_backbone=False):
        super().__init__()
        self.temperature = config["temperature"]
        self.kd = config["kd"]
        self.feature = config["feature"]
        self.adapter = None if report_backbone else nn.Linear(384, 768, bias=True)

    def forward(self, student, teacher, targets, valid):
        """One logical batch. Only hard supervision uses the observation mask."""
        logits, x = student
        reference, y = teacher
        loss, n = masked_bce_components(logits.float(), targets, valid)
        if n <= 0:
            raise ValueError("No observed labels in the batch")
        loss = (
            loss / n
            + self.kd
            * bernoulli_kl_sum(logits, reference, self.temperature)
            / logits.numel()
        )
        if self.adapter is not None:
            loss = loss + self.feature * feature_cosine_sum(self.adapter(x), y) / len(x)
        return loss


def sam_step(model, optimizer, chunks, rho=0.05):
    """Two passes over identical (image, target, valid) chunks of one logical batch."""
    chunks = list(chunks)
    denominator = sum(mask.sum().item() for _, _, mask in chunks)
    if not denominator:
        raise ValueError("Empty supervision")

    def backward():
        optimizer.zero_grad(set_to_none=True)
        for image, target, mask in chunks:
            with torch.autocast(
                image.device.type, dtype=torch.bfloat16, enabled=image.is_cuda
            ):
                logits, _ = model(image)
            numerator, _ = masked_bce_components(logits.float(), target, mask)
            (numerator / denominator).backward()

    backward()
    params = [p for p in model.parameters() if p.grad is not None]
    norm = torch.sqrt(sum(p.grad.detach().float().pow(2).sum() for p in params)).item()
    if not math.isfinite(norm) or norm <= 0:
        raise RuntimeError("Invalid gradient norm")
    changes = []
    try:
        with torch.no_grad():
            for p in params:
                delta = p.grad * (rho / (norm + 1e-12))
                p.add_(delta)
                changes.append((p, delta))
        backward()
    finally:
        with torch.no_grad():
            for p, delta in changes:
                p.sub_(delta)
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
