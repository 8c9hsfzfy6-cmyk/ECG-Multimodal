# ECG-Multimodal

**Multimodal Representation Learning and Knowledge Distillation for 12-Lead Electrocardiograms**

## Overview

Research code for learning image representations from ECG images, character-level Chinese reports and structured measurements. Image classification and autoregressive reporting use separate student pathways. This repository contains model and optimization kernels, without the institutional data pipeline or experiment orchestration.

## Model Architecture

| Paper model | Implementation | Role |
| --- | --- | --- |
| MAE | `BaseMAE`, `SmallMAE` | ViT-B/16 and ViT-S/16 masked pretraining |
| S7 | `ECGReportTeacher` | Joint representation learning |
| H7 | `ImageClassifier()` | Image-only teacher with a folded linear probe and SAM |
| H7-I3 | `ImageClassifier(student=True)` | Classification student with its original trained head |
| T1 | `ReportSystem(vocab_size)` | Report teacher with final decoder layer and output projection refinement |
| U0 | `ReportSystem(vocab_size, student=True)` | Report student with the separately distilled S7-I1 image backbone |

Pretraining uses 256 x 448 images. The base and small models mask 50% and 75% of patches respectively. Both reconstruct masked pixels. Use `transfer_encoder` to interpolate the patch position grid while preserving the class token. Classification averages normalized patch tokens excluding CLS. Reporting keeps all image tokens, projects them to width 512 and concatenates typed field tokens for a six-layer causal Transformer decoder.

## Multimodal Learning Objectives

| Term | Objective | Weight |
| --- | --- | ---: |
| R | Next-character cross-entropy excluding padding | 1.00 |
| Cit | Symmetric image and text contrast | 0.05 |
| Mit | Image and text matching | 0.10 |
| Cip | Symmetric image and measurement contrast | 0.05 |
| Mip | Image and measurement matching | 0.10 |
| P | Huber loss averaged over observed measurement fields | 0.10 |
| M | Masked reconstruction with a 50% mask | 0.05 |

Contrastive temperature is 0.07. Equal normalized-report keys exclude false negatives. Measurement pairs are excluded when missingness patterns match and every absolute standardized difference is below 0.05. Matching uses the first eligible negative per anchor. Demographics condition generation only. The auxiliary text encoder receives full targets during training only.

## Knowledge Distillation

Use the same augmented image for teacher and student. Hard-label BCE uses observed entries only. The output term averages Bernoulli KL over all twelve teacher probabilities at temperature 2 and multiplies by the squared temperature. The feature term averages one minus cosine similarity after a learned 384-to-768 projection. Both terms have weight 0.1 in addition to BCE. Include the adapter parameters in the optimizer and discard the adapter for inference.

For the report backbone, use `Distillation(config["distillation"], report_backbone=True)` with the separate S7-derived classification teacher. This retains BCE and output transfer only. The H7-I3 classifier is never substituted for this backbone.

## Installation

Use Python 3.11. Install a compatible PyTorch and torchvision build for your hardware, then run from the repository root:

```bash
python -m pip install -r requirements.txt
python -B train.py
python -B inference.py --help
```

The training entry point runs a random synthetic smoke test without optimizer updates or downloads. It uses reduced spatial grids for joint backward and full downstream grids for classification and reporting. A CUDA device with BF16 support is recommended. CPU execution can be slow.

## Data Format

Supply your own tensors. Batch files for inference are plain tensor dictionaries saved with PyTorch.

- `image`: float tensor [B, 3, 384, 672]. Preserve aspect ratio, resize and pad before normalization to [-1, 1]. For joint training also provide `image_raw` in [0, 1].
- `parameters`: float tensor [B, 10] ordered as sex, age, heart rate, PR, QT, QTc, SV1, QRS duration, axis and RV5. Use consistent coding and units across training and inference.
- `parameter_missing`: boolean [B, 10], true for missing entries. Supply raw fields for the inference CLI. For training, use `standardize` with your own training means and positive scales, then zero missing entries.
- Report metadata is a local JSON object with `tokens` (ordered list), `bos`, `eos`, `mean` and `scale` (ten values each for the latter two). Reserve indices 0, 1, 2 and 3 for padding, unknown, start and end. Use `encode_report` to build shifted `decoder_input` and `report_target` integer tensors [B, 256]. Provide `report_hash` as a sequence of equality keys for normalized reports, one per row.
- Classification requires only images at inference. For training, use finite binary targets and observation masks of shape [B, 12] in your own fixed label order. Use finite placeholder targets at unobserved entries.

## Training

The following API operates on your own full logical batches. Provide a device-resident dictionary as described above. Set learning-rate schedules, validation and checkpoint storage in the calling application.

```python
from pathlib import Path
import torch
import yaml
from models.multimodal import ECGReportTeacher, ReportTeacherConfig
from train import train_joint_batch

config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf8"))
def build_joint(vocab_size, device, pretrained):
    from models.mae import transfer_encoder
    net = ECGReportTeacher(ReportTeacherConfig(vocab_size)).to(device)
    transfer_encoder(pretrained, net.image_encoder)
    opt = config["training"]
    other = [p for k, p in net.named_parameters() if not k.startswith("image_encoder.")]
    optimizer = torch.optim.AdamW([
        {"params": net.image_encoder.parameters(), "lr": opt["encoder_lr"]},
        {"params": other, "lr": opt["new_lr"]},
    ], weight_decay=opt["weight_decay"])
    return net, optimizer

def update(net, optimizer, batch):
    return train_joint_batch(net, optimizer, batch, config)
```

- MAE forwards return loss, prediction and mask. The base model takes images, sample keys, mask ratio, seed and epoch. The small model takes images and mask ratio.
- Joint optimization caches representations over 16 microbatches of two images and replays gradients with restored RNG states. Keep the original common initialization separately for report student training.
- For H7, call `initialize_teacher(joint, probe, mean, std)` with a trained linear probe state dictionary and its feature normalization. Use `sam_step` with the optimizer and a list of image, target and mask tuples. Both passes use the same logical batch.
- For classification distillation, use the frozen H7 outputs in evaluation mode. Pass the student and teacher (logits, features) tuples, targets and masks to `Distillation`.
- For reporting, call `initialize(trained_joint)` on the teacher or `initialize(common_joint, distilled_encoder)` on the student. Use `backward_reports` between optimizer zeroing and stepping. The student's image encoder remains frozen. Use only trainable parameters in the optimizer.

## Inference

Supply your own matching plain state dictionary. The loader checks all parameter names and shapes. Add `--student` for a student architecture and `--device cuda` for GPU inference.

```bash
python inference.py classify classifier.pt batch.pt
python inference.py report generator.pt batch.pt --metadata metadata.json
```

Classification returns sigmoid probabilities. Reporting greedily extends the prefix up to 255 steps and renders through the first end token. No target reports are required.

## Data and Model Availability

Ethics and privacy restrictions prohibit distribution of institutional data in any form, including anonymized or transformed materials. No clinical records, examples, derived features, vocabularies, normalization statistics or trained weights are provided. All built-in examples generate random tensors independently.

## Limitations

For research only. This software is not a clinical diagnostic tool. Smoke tests check implementation behavior and do not validate clinical performance. Reproducing a trained system requires independently authorized data, preprocessing conventions, training schedules and model selection.

The code imports PyTorch, torchvision through timm, timm and PyYAML as external packages. Vision blocks and patch embeddings use timm. The design draws on masked autoencoders (He et al.), sharpness-aware minimization (Foret et al.) and knowledge distillation (Hinton et al.). Third-party packages retain their own licenses.

