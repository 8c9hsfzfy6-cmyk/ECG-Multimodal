import torch
from torch import nn
from .multimodal import FieldTokenizer, ReportMAEViTEncoder


class ReportSystem(nn.Module):

    def __init__(self, vocab_size, student=False):
        super().__init__()
        self.student = student
        self.pad_index = 0
        self.parameter_encoder = FieldTokenizer(8, 256)
        self.demographic_encoder = FieldTokenizer(2, 256)
        self.parameter_memory = nn.Linear(256, 512)
        self.demographic_memory = nn.Linear(256, 512)
        self.memory_type = nn.Embedding(3, 512)
        self.token_embedding = nn.Embedding(vocab_size, 512, padding_idx=0)
        self.report_pos = nn.Parameter(torch.zeros(1, 256, 512))
        layer = nn.TransformerDecoderLayer(
            512, 8, 2048, 0.1, batch_first=True, norm_first=True
        )
        self.report_decoder = nn.TransformerDecoder(layer, 6, norm=nn.LayerNorm(512))
        self.vocab_head = nn.Linear(512, vocab_size)
        dim, heads = (768, 12) if not student else (384, 6)
        self.image_encoder = ReportMAEViTEncoder(
            (384, 672), 16, dim, 12, heads, activation_checkpointing=False
        )
        self.image_memory = nn.Linear(dim, 512)
        self.image_encoder.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.image_encoder.eval()
        return self

    def memory(self, batch):
        """Return projected image and field tokens [B, 1019, 512] with True for missing positions."""
        values, missing = (batch["parameters"], batch["parameter_missing"])
        p, _ = self.parameter_encoder(values[:, 2:], missing[:, 2:])
        d, _ = self.demographic_encoder(values[:, :2], missing[:, :2])
        mem = [
            self.parameter_memory(p) + self.memory_type.weight[1],
            self.demographic_memory(d) + self.memory_type.weight[2],
        ]
        masks = [missing[:, 2:], missing[:, :2]]
        with torch.no_grad():
            visual = self.image_encoder.forward_tokens(batch["image"])
        visual_shape = list(visual.shape)
        mem.insert(0, self.image_memory(visual) + self.memory_type.weight[0])
        masks.insert(
            0, torch.zeros(visual.shape[:2], dtype=torch.bool, device=visual.device)
        )
        padding = torch.cat(masks, 1)
        if padding.all(1).any():
            raise RuntimeError(
                "All conditioning fields missing: unsafe all-masked memory"
            )
        return (torch.cat(mem, 1), padding, visual_shape)

    def decode(self, memory, padding, ids):
        target = self.token_embedding(ids) + self.report_pos[:, : ids.shape[1]]
        causal = torch.ones(
            (ids.shape[1], ids.shape[1]), dtype=torch.bool, device=ids.device
        ).triu(1)
        decoded = self.report_decoder(
            target,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=ids.eq(0),
            memory_key_padding_mask=padding,
        )
        return self.vocab_head(decoded)

    def forward(self, batch):
        memory, padding, visual_shape = self.memory(batch)
        return (self.decode(memory, padding, batch["decoder_input"]), visual_shape)

    @torch.inference_mode()
    def generate(self, batch, bos, eos):
        """Greedy decoding, [B, time] including BOS. Read through first EOS."""
        memory, pad, _ = self.memory(batch)
        ids = torch.full(
            (memory.size(0), 1), bos, dtype=torch.long, device=memory.device
        )
        for _ in range(255):
            ids = torch.cat(
                [ids, self.decode(memory, pad, ids)[:, -1].argmax(-1)[:, None]], 1
            )
            if ids.eq(eos).any(1).all():
                break
        return ids

    def initialize(self, joint, student_encoder=None):
        """Use the common initial state for the student or a trained joint model for the teacher."""
        source = joint.state_dict()
        target = self.state_dict()
        if self.student != (student_encoder is not None):
            raise ValueError("Student requires its own distilled image encoder")
        for key in target:
            if not self.student or not key.startswith(
                ("image_encoder.", "image_memory.")
            ):
                target[key] = source[key]
        self.load_state_dict(target, strict=True)
        if self.student:
            self.image_encoder.load_state_dict(
                student_encoder.state_dict(), strict=True
            )
        else:
            self.requires_grad_(False)
            self.report_decoder.layers[-1].requires_grad_(True)
            self.vocab_head.requires_grad_(True)
        return self
