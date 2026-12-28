import math
import time
import torch
from models.multimodal import ECGReportTeacher
from losses import (
    cache_representation_gradients,
    report_nll,
    ecg_parameter_prediction_loss,
)


def split_parameters(batch):
    x, m = batch["parameters"], batch["parameter_missing"]
    return dict(
        ecg_parameters=x[:, 2:],
        ecg_missing=m[:, 2:],
        demographics=x[:, :2],
        demographic_missing=m[:, :2],
    )


def forward_core(model: ECGReportTeacher, batch: dict) -> tuple[dict, dict]:
    split = split_parameters(batch)
    core = model.forward_core(
        batch["image"],
        split["ecg_parameters"],
        split["ecg_missing"],
        split["demographics"],
        split["demographic_missing"],
        batch["decoder_input"],
    )
    return core, split


def representation_pass(model, batch: dict) -> tuple[dict[str, torch.Tensor], dict]:
    split = split_parameters(batch)
    image_tokens = model.image_encoder.forward_tokens(batch["image"])
    parameter_tokens, parameter_global = model.parameter_encoder(
        split["ecg_parameters"], split["ecg_missing"]
    )
    padding = batch["report_target"].eq(model.pad_index)
    text_tokens, text_global = model.text_encoder(batch["report_target"], padding)
    return {
        "image_tokens": image_tokens,
        "parameter_tokens": parameter_tokens,
        "parameter_global": parameter_global,
        "text_tokens": text_tokens,
        "text_global": text_global,
    }, split


def joint_step(
    model,
    raw_chunks: list[dict],
    device,
    optimizer,
    config: dict,
    temperature,
    weights,
    accumulation: int,
    execute_step: bool,
) -> tuple[dict, dict]:
    """Cache logical-batch gradients, replay each microbatch and optionally update."""
    if not raw_chunks or accumulation != len(raw_chunks):
        raise ValueError("Expected a full logical batch")
    optimizer.zero_grad(set_to_none=True)
    cached_representations, rng_states, metadata = [], [], []
    report_hashes: list[str] = []
    started = time.time()
    model.train()
    for batch in raw_chunks:
        rng_states.append(
            {
                "cpu": torch.get_rng_state().clone(),
                "cuda": [state.clone() for state in torch.cuda.get_rng_state_all()],
            }
        )
        with torch.no_grad(), torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            representations, split = representation_pass(model, batch)
            cached_representations.append(
                {name: value.detach() for name, value in representations.items()}
            )
        metadata.append(
            {
                "text_padding": batch["report_target"].eq(model.pad_index),
                "ecg_missing": split["ecg_missing"],
                "ecg_parameters": split["ecg_parameters"],
            }
        )
        report_hashes.extend(list(batch["report_hash"]))
    text_padding = torch.cat([item["text_padding"] for item in metadata], 0)
    ecg_missing = torch.cat([item["ecg_missing"] for item in metadata], 0)
    ecg_parameters = torch.cat([item["ecg_parameters"] for item in metadata], 0)
    report_forbidden = torch.tensor(
        [[x == y for y in report_hashes] for x in report_hashes], device=device
    )
    parameter_forbidden = (ecg_parameters[:, None] - ecg_parameters[None]).abs().lt(
        0.05
    ).all(-1) & ecg_missing[:, None].eq(ecg_missing[None]).all(-1)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        cached_grads, auxiliary_metrics, pool_stats = cache_representation_gradients(
            model,
            cached_representations,
            text_padding,
            ecg_missing,
            report_forbidden,
            parameter_forbidden,
            temperature,
            weights,
        )
    direct_sums = {"report": 0.0, "parameter": 0.0, "mim": 0.0}
    samples = 0
    for chunk_index, raw in enumerate(raw_chunks):
        torch.set_rng_state(rng_states[chunk_index]["cpu"])
        torch.cuda.set_rng_state_all(rng_states[chunk_index]["cuda"])
        batch = raw
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            core, split = forward_core(model, batch)
            padding = batch["report_target"].eq(model.pad_index)
            text_tokens, text_global = model.text_encoder(
                batch["report_target"], padding
            )
            report = report_nll(core["logits"], batch["report_target"], model.pad_index)
            parameter, _ = ecg_parameter_prediction_loss(
                model.predict_parameters(core["image_tokens"][:, 0]),
                split["ecg_parameters"],
                split["ecg_missing"],
            )
            mim, _ = model.mim(
                batch["image"], batch["image_raw"], float(config["model"]["mim_ratio"])
            )
            direct = (
                float(weights["report"]) * report
                + float(weights["parameter"]) * parameter
                + float(weights["mim"]) * mim
            ) / accumulation
            replay = {
                "image_tokens": core["image_tokens"],
                "parameter_tokens": core["parameter_tokens"],
                "parameter_global": core["parameter_global"],
                "text_tokens": text_tokens,
                "text_global": text_global,
            }
        names = tuple(cached_grads[chunk_index])
        torch.autograd.backward(
            (direct, *(replay[name] for name in names)),
            (None, *(cached_grads[chunk_index][name] for name in names)),
        )
        n = int(batch["image"].shape[0])
        samples += n
        direct_sums["report"] += float(report.detach()) * n
        direct_sums["parameter"] += float(parameter.detach()) * n
        direct_sums["mim"] += float(mim.detach()) * n
    grad_norm = float(
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["training"]["gradient_clip"])
        )
    )
    finite_gradients = math.isfinite(grad_norm) and all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )
    if not finite_gradients:
        raise RuntimeError("non-finite logical-batch joint gradients")
    if execute_step:
        optimizer.step()
    raw = {name: value / samples for name, value in direct_sums.items()}
    for name in ("contrast_it", "contrast_ip", "match_it", "match_ip"):
        raw[name] = float(auxiliary_metrics[name])
    weighted_total = sum(float(weights[name]) * raw[name] for name in raw)
    return {
        **raw,
        "total": weighted_total,
        "samples": samples,
        "micro_batches": len(raw_chunks),
        "seconds": time.time() - started,
        "grad_norm_preclip": grad_norm,
        "optimizer_step": bool(execute_step),
    }, {**pool_stats.to_dict(), "finite_gradients": finite_gradients}


def encode_report(text, tokens):
    """Character targets with PAD, UNK, BOS and EOS at indices 0 through 3."""
    if len(text) + 2 > 256:
        raise ValueError("Refusing to truncate the report")
    lookup = {token: i for i, token in enumerate(tokens)}
    content = [lookup.get(ch, 1) for ch in text]
    tail = [0] * (255 - len(content))
    return torch.tensor([2, *content, *tail]), torch.tensor([*content, 3, *tail])


def backward_reports(model, batches):
    """Accumulate next-character gradients over an iterable of equally weighted microbatches."""
    batches = list(batches)
    if not batches:
        raise ValueError("Empty batch")
    for batch in batches:
        logits, _ = model(batch)
        loss = report_nll(logits, batch["report_target"], model.pad_index)
        (loss / len(batches)).backward()


def train_joint_batch(model, optimizer, batch, config):
    """Execute one complete logical batch of device-resident tensors."""
    size = config["training"]["micro_batch"]
    count = config["training"]["accumulation"]
    if len(batch["image"]) != size * count:
        raise ValueError("Expected the configured full logical batch")
    chunks = [
        {k: v[i : i + size] for k, v in batch.items()}
        for i in range(0, size * count, size)
    ]
    device = batch["image"].device
    temperature = torch.tensor(
        config["model"]["contrastive_temperature"], device=device
    )
    return joint_step(
        model,
        chunks,
        device,
        optimizer,
        config,
        temperature,
        config["weights"],
        count,
        True,
    )


def smoke():
    """Random tensors only. Exercise both MAEs, seven losses and backward without updating weights."""
    from pathlib import Path
    import yaml
    from models.mae import BaseMAE, SmallMAE, transfer_encoder
    from models.multimodal import ReportTeacherConfig
    from models.classification import ImageClassifier, Distillation
    from models.report_generation import ReportSystem
    from inference import standardize

    torch.manual_seed(17)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text("utf8"))
    raw = torch.rand(2, 3, 64, 96, device=device)
    with torch.no_grad():
        for small in (False, True):
            model = (SmallMAE if small else BaseMAE)(image_size=(64, 96)).to(device)
            loss, patches, mask = (
                model(raw, cfg["mae"]["small_mask"])
                if small
                else model(raw, ["a", "b"], cfg["mae"]["base_mask"], 17, 0)
            )
            assert torch.isfinite(loss) and mask.sum() > 0
            classifier = ImageClassifier(small).to(device)
            transfer_encoder(model, classifier.encoder)
            del model, classifier
    print("Masked reconstruction and transfer passed")
    joint = ECGReportTeacher(
        ReportTeacherConfig(vocab_size=32, image_size=(64, 96))
    ).to(device)
    opt = torch.optim.AdamW(joint.parameters())
    chunks = []
    for j in range(2):
        x = torch.randn(2, 10, device=device)
        missing = torch.rand_like(x) < 0.15
        missing[:, 2] = False
        missing[0, 3] = True
        ids = torch.randint(4, 32, (2, 9), device=device)
        ids[:, 0] = 2
        ids[:, -1] = 3
        if j == 0:
            ids[1] = ids[0]
        chunks.append(
            dict(
                image=raw * 2 - 1,
                image_raw=raw,
                parameters=standardize(
                    x, missing, torch.zeros_like(x), torch.ones_like(x)
                ),
                parameter_missing=missing,
                decoder_input=ids[:, :-1],
                report_target=ids[:, 1:],
                report_hash=[tuple(r.tolist()) for r in ids],
            )
        )
    metrics, _ = joint_step(
        joint,
        chunks,
        device,
        opt,
        cfg,
        torch.tensor(cfg["model"]["contrastive_temperature"], device=device),
        cfg["weights"],
        len(chunks),
        False,
    )
    assert all(math.isfinite(metrics[k]) and metrics[k] > 0 for k in cfg["weights"])
    assert joint.image_encoder.patch_embed.proj.weight.grad is not None
    print("Joint backward", {k: round(metrics[k], 4) for k in cfg["weights"]})
    del joint, opt
    image = torch.randn(2, 3, 384, 672, device=device)
    with torch.no_grad():
        teacher = ImageClassifier().to(device).eval()(image)
    student = ImageClassifier(True).to(device)(image)
    assert teacher[0].shape == student[0].shape == (2, 12)
    objective = Distillation(cfg["distillation"]).to(device)
    valid = torch.rand_like(student[0]) > 0.2
    valid[0, 0] = False
    labels = torch.rand_like(student[0]).round()
    loss = objective(student, teacher, labels, valid)
    assert torch.isfinite(loss)
    loss.backward()
    assert objective.adapter.weight.grad is not None
    print("Classification and joint distillation passed")
    with torch.inference_mode():
        batch = dict(chunks[0], image=image)
        for small in (False, True):
            report = ReportSystem(32, small).to(device).eval()
            assert report(batch)[0].shape == (2, 8, 32)
            assert report.generate(batch, 2, 3).size(0) == 2
    print("Report forward and greedy decoding passed")


if __name__ == "__main__":
    smoke()
