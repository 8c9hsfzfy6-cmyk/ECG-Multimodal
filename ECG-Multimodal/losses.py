from dataclasses import asdict, dataclass
from typing import Sequence

import torch

import torch.nn.functional as F


@dataclass(frozen=True)
class AuxiliaryBatchStats:
    logical_batch_size: int
    contrast_it_pool: int
    contrast_ip_pool: int
    match_it_anchors: int
    match_ip_anchors: int
    it_legal_negative_pairs: int
    ip_legal_negative_pairs: int
    it_skipped_anchors: int
    ip_skipped_anchors: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def candidate_statistics(
    valid: torch.Tensor, forbidden: torch.Tensor
) -> tuple[int, int, int]:
    """Return valid anchors, directed legal-negative pairs, skipped anchors."""
    indices = valid.nonzero(as_tuple=False).flatten()
    legal_pairs = 0
    usable = 0
    for row in indices.tolist():
        candidates = [
            column
            for column in indices.tolist()
            if column != row and not bool(forbidden[row, column])
        ]
        legal_pairs += len(candidates)
        usable += int(bool(candidates))
    return int(indices.numel()), int(legal_pairs), int(indices.numel() - usable)


def auxiliary_objective(
    model,
    image_tokens: torch.Tensor,
    parameter_tokens: torch.Tensor,
    parameter_global: torch.Tensor,
    text_tokens: torch.Tensor,
    text_global: torch.Tensor,
    text_padding: torch.Tensor,
    parameter_missing: torch.Tensor,
    report_forbidden: torch.Tensor,
    parameter_forbidden: torch.Tensor,
    temperature: torch.Tensor,
    weights: dict[str, float],
) -> tuple[torch.Tensor, dict[str, torch.Tensor | int], AuxiliaryBatchStats]:
    text_valid = (~text_padding).any(1)
    parameter_valid = (~parameter_missing).any(1)
    losses: dict[str, torch.Tensor | int] = {}
    losses["contrast_it"], losses["contrast_it_n"] = symmetric_contrastive(
        model.image_projector(image_tokens[:, 0]),
        model.text_projector(text_global),
        temperature,
        text_valid,
        report_forbidden,
    )
    losses["contrast_ip"], losses["contrast_ip_n"] = symmetric_contrastive(
        model.image_projector(image_tokens[:, 0]),
        model.parameter_projector(parameter_global),
        temperature,
        parameter_valid,
        parameter_forbidden,
    )
    losses["match_it"], losses["match_it_n"] = matching_loss(
        model.it_matcher,
        text_tokens,
        text_padding,
        image_tokens[:, 1:],
        text_valid,
        report_forbidden,
    )
    losses["match_ip"], losses["match_ip_n"] = matching_loss(
        model.ip_matcher,
        parameter_tokens,
        parameter_missing,
        image_tokens[:, 1:],
        parameter_valid,
        parameter_forbidden,
    )
    total = sum(
        float(weights[name]) * losses[name]
        for name in ("contrast_it", "contrast_ip", "match_it", "match_ip")
    )
    it_valid, it_pairs, it_skipped = candidate_statistics(text_valid, report_forbidden)
    ip_valid, ip_pairs, ip_skipped = candidate_statistics(
        parameter_valid, parameter_forbidden
    )
    stats = AuxiliaryBatchStats(
        logical_batch_size=int(image_tokens.shape[0]),
        contrast_it_pool=int(losses["contrast_it_n"]),
        contrast_ip_pool=int(losses["contrast_ip_n"]),
        match_it_anchors=int(losses["match_it_n"]),
        match_ip_anchors=int(losses["match_ip_n"]),
        it_legal_negative_pairs=it_pairs,
        ip_legal_negative_pairs=ip_pairs,
        it_skipped_anchors=it_skipped,
        ip_skipped_anchors=ip_skipped,
    )
    return total, losses, stats


def cache_representation_gradients(
    model,
    representations: Sequence[dict[str, torch.Tensor]],
    text_padding: torch.Tensor,
    parameter_missing: torch.Tensor,
    report_forbidden: torch.Tensor,
    parameter_forbidden: torch.Tensor,
    temperature: torch.Tensor,
    weights: dict[str, float],
) -> tuple[list[dict[str, torch.Tensor]], dict[str, float | int], AuxiliaryBatchStats]:
    """Backprop the exact full logical-batch auxiliary graph into detached leaves.

    Projector and matcher parameter gradients are produced here.  Returned leaf
    gradients are then applied to recomputed encoder representations, so no
    detached historical embedding is treated as an encoder gradient.
    """
    names = (
        "image_tokens",
        "parameter_tokens",
        "parameter_global",
        "text_tokens",
        "text_global",
    )
    sizes = [int(chunk["image_tokens"].shape[0]) for chunk in representations]
    leaves = {
        name: torch.cat([chunk[name] for chunk in representations], 0)
        .detach()
        .requires_grad_(True)
        for name in names
    }
    total, raw, stats = auxiliary_objective(
        model=model,
        image_tokens=leaves["image_tokens"],
        parameter_tokens=leaves["parameter_tokens"],
        parameter_global=leaves["parameter_global"],
        text_tokens=leaves["text_tokens"],
        text_global=leaves["text_global"],
        text_padding=text_padding,
        parameter_missing=parameter_missing,
        report_forbidden=report_forbidden,
        parameter_forbidden=parameter_forbidden,
        temperature=temperature,
        weights=weights,
    )
    total.backward()
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    cached: list[dict[str, torch.Tensor]] = []
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        cached.append(
            {name: leaves[name].grad[start:end].detach().clone() for name in names}
        )
    metrics: dict[str, float | int] = {
        "weighted_auxiliary_total": float(total.detach())
    }
    for name, value in raw.items():
        metrics[name] = float(value.detach()) if torch.is_tensor(value) else int(value)
    return cached, metrics, stats


def report_nll(
    logits: torch.Tensor, target: torch.Tensor, pad_index: int
) -> torch.Tensor:
    return F.cross_entropy(
        logits.flatten(0, 1), target.flatten(), ignore_index=pad_index
    )


def symmetric_contrastive(
    left: torch.Tensor,
    right: torch.Tensor,
    temperature: torch.Tensor,
    valid: torch.Tensor,
    false_negative: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    indices = valid.nonzero(as_tuple=False).flatten()
    if indices.numel() < 2:
        return (left.sum() + right.sum()) * 0, 0
    left = F.normalize(left[indices], dim=-1)
    right = F.normalize(right[indices], dim=-1)
    logits = left @ right.T / temperature.clamp_min(1e-4)
    if false_negative is not None:
        excluded = false_negative[indices][:, indices].clone()
        excluded.fill_diagonal_(False)
        logits = logits.masked_fill(excluded, -torch.inf)
    labels = torch.arange(logits.shape[0], device=logits.device)
    finite_negatives = (
        torch.isfinite(logits)
        & ~torch.eye(len(labels), dtype=torch.bool, device=logits.device)
    ).any(1)
    if not finite_negatives.all():
        keep = finite_negatives.nonzero(as_tuple=False).flatten()
        if keep.numel() < 2:
            return (left.sum() + right.sum()) * 0, 0
        logits = logits[keep][:, keep]
        labels = torch.arange(len(keep), device=logits.device)
    return (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
    ) / 2, int(logits.shape[0])


def matching_loss(
    matcher,
    query: torch.Tensor,
    padding: torch.Tensor,
    image_patches: torch.Tensor,
    valid: torch.Tensor,
    forbidden: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    indices = valid.nonzero(as_tuple=False).flatten()
    if indices.numel() < 2:
        return (query.sum() + image_patches.sum()) * 0, 0
    chosen = []
    for row in indices.tolist():
        candidates = [
            column
            for column in indices.tolist()
            if column != row and not bool(forbidden[row, column])
        ]
        if candidates:
            chosen.append((row, candidates[0]))
    if not chosen:
        return (query.sum() + image_patches.sum()) * 0, 0
    anchors = torch.tensor([x[0] for x in chosen], device=query.device)
    negatives = torch.tensor([x[1] for x in chosen], device=query.device)
    pos = matcher(query[anchors], padding[anchors], image_patches[anchors])
    neg = matcher(query[anchors], padding[anchors], image_patches[negatives])
    logits = torch.cat((pos, neg), 0)
    labels = torch.cat(
        (
            torch.ones(len(pos), dtype=torch.long, device=query.device),
            torch.zeros(len(neg), dtype=torch.long, device=query.device),
        )
    )
    return F.cross_entropy(logits, labels), len(chosen)


def ecg_parameter_prediction_loss(
    prediction: torch.Tensor, target: torch.Tensor, missing: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Field-balanced Huber loss for the eight continuous ECG measurements.

    Age and sex are intentionally absent from all three tensors.  The loss is
    averaged over fields after masking, matching the historical field-balanced
    parameter objective without treating the first ECG measurement as sex.
    """
    if prediction.shape != target.shape or target.shape != missing.shape:
        raise ValueError(
            f"ECG parameter shape mismatch: prediction={prediction.shape}, "
            f"target={target.shape}, missing={missing.shape}"
        )
    losses = []
    valid_counts = []
    for index in range(target.shape[1]):
        valid = ~missing[:, index]
        valid_counts.append(valid.sum())
        if valid.any():
            losses.append(F.huber_loss(prediction[valid, index], target[valid, index]))
    if not losses:
        return prediction.sum() * 0, torch.stack(valid_counts)
    return torch.stack(losses).mean(), torch.stack(valid_counts)


def masked_bce_components(
    logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    element = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (element * masks).sum(), masks.sum()


def bernoulli_kl_sum(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Numerically stable sum of independent Bernoulli KL(q_teacher || p_student)."""

    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have identical shapes")
    student = student_logits.float() / float(temperature)
    teacher = teacher_logits.detach().float() / float(temperature)
    q = torch.sigmoid(teacher)
    log_q = -F.softplus(-teacher)
    log_one_minus_q = -F.softplus(teacher)
    log_p = -F.softplus(-student)
    log_one_minus_p = -F.softplus(student)
    element = q * (log_q - log_p) + (1.0 - q) * (log_one_minus_q - log_one_minus_p)
    return float(temperature) ** 2 * element.sum()


def feature_cosine_sum(
    student_projected: torch.Tensor, teacher_feature: torch.Tensor
) -> torch.Tensor:
    if student_projected.shape != teacher_feature.shape:
        raise ValueError(
            "projected student and teacher features must have identical shapes"
        )
    return (
        1.0
        - F.cosine_similarity(
            student_projected.float(), teacher_feature.detach().float(), dim=1
        )
    ).sum()
