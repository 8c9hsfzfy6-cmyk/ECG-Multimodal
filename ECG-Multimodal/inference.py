"""Inference on user-supplied tensors. No institutional assets are distributed."""

import argparse
import json
import torch
from models.report_generation import ReportSystem
from models.classification import ImageClassifier


def standardize(values, missing, mean, scale):
    """Standardize [B,10] ordered fields and zero out explicitly missing entries."""
    if (
        values.shape != missing.shape
        or values.shape[-1] != 10
        or missing.dtype != torch.bool
    ):
        raise ValueError("Expected matching ten-field values and boolean masks")
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid scales")
    x = ((values - mean) / scale).masked_fill(missing, 0.0)
    if not torch.isfinite(x).all():
        raise ValueError("Invalid observed values")
    return x


def render(row, tokens, bos, eos):
    text = []
    for index in row[1:].tolist():
        if index == eos:
            break
        if index not in (0, bos):
            text.append(tokens[index])
    return "".join(text)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("classify", "report"))
    parser.add_argument("weights")
    parser.add_argument("batch")
    parser.add_argument("--metadata")
    parser.add_argument("--student", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    batch = torch.load(args.batch, map_location=args.device, weights_only=True)
    if args.task == "report":
        if not args.metadata:
            parser.error("Report generation requires --metadata")
        with open(args.metadata, encoding="utf8") as f:
            meta = json.load(f)
        tokens, bos, eos = meta["tokens"], meta["bos"], meta["eos"]
        if not (0 < bos < len(tokens) and 0 < eos < len(tokens) and bos != eos):
            raise ValueError("Invalid boundary IDs")
        model = ReportSystem(len(tokens), args.student)
        batch["parameters"] = standardize(
            batch["parameters"],
            batch["parameter_missing"],
            *[torch.tensor(meta[key], device=args.device) for key in ("mean", "scale")]
        )
    else:
        model = ImageClassifier(args.student)
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True), strict=True
    )
    model.to(args.device).eval()
    if args.task == "report":
        for row in model.generate(batch, bos, eos):
            print(render(row, tokens, bos, eos))
    else:
        print(model(batch["image"])[0].sigmoid().cpu())


if __name__ == "__main__":
    main()
