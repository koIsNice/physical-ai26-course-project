"""ACT with class-specific concept features routed to the action decoder."""

import math

from lerobot.policies.act.modeling_act import ACTPolicy
from torch import nn
from torch.nn import functional as F
import torch


CONCEPT_WEIGHT = 0.2
CONCEPT_DIM = 128
CONCEPT_CLASSES = (3, 3)


class ConceptEncoderLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embeddings = nn.ParameterList(
            [nn.Parameter(torch.empty(size, CONCEPT_DIM)) for size in CONCEPT_CLASSES]
        )
        self.queries = nn.ModuleList([nn.Linear(width, CONCEPT_DIM) for _ in CONCEPT_CLASSES])
        self.keys = nn.ModuleList([nn.Linear(CONCEPT_DIM, CONCEPT_DIM) for _ in CONCEPT_CLASSES])
        self.values = nn.ModuleList([nn.Linear(CONCEPT_DIM, CONCEPT_DIM) for _ in CONCEPT_CLASSES])
        self.projection = nn.Linear(width + len(CONCEPT_CLASSES)*CONCEPT_DIM, width)
        for embedding in self.embeddings:
            nn.init.normal_(embedding, std=0.2)
        self.log_probabilities = None

    def forward(self, x, pos_embed=None, key_padding_mask=None):
        if key_padding_mask is not None:
            raise ValueError("The concept layer replaces the observation encoder, not the VAE encoder")
        query_input = x if pos_embed is None else x + pos_embed
        outputs = [x]
        predictions = []
        for embedding, q, k, v in zip(self.embeddings, self.queries, self.keys, self.values, strict=True):
            weights = ((q(query_input) @ k(embedding).T) / math.sqrt(CONCEPT_DIM)).softmax(-1)
            outputs.append(weights @ v(embedding))
            if self.training:
                predictions.append(weights.mean(0).clamp_min(1e-8).log())
        self.log_probabilities = predictions if self.training else None
        return self.projection(torch.cat(outputs, dim=-1))


class ConceptACTPolicy(ACTPolicy):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.model.encoder.layers[-1] = ConceptEncoderLayer(config.dim_model)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        kwargs.setdefault("strict", True)
        return super().from_pretrained(*args, **kwargs)

    def forward(self, batch):
        loss, details = super().forward(batch)
        if "concept_targets" not in batch:
            return loss, details
        concept_layer = self.model.encoder.layers[-1]
        probabilities = concept_layer.log_probabilities
        concept_layer.log_probabilities = None
        targets = batch["concept_targets"]
        eligible = batch["concept_eligible"]
        concept_errors = [
            F.cross_entropy(log_probs, targets[:, i], reduction="none", label_smoothing=.05)
            for i, log_probs in enumerate(probabilities)
        ]
        per_sample = torch.stack(concept_errors).mean(0)
        auxiliary = (per_sample * eligible).sum() / eligible.sum().clamp_min(1)
        details.update(concept_loss=auxiliary.item(), concept_eligible=eligible.sum().item())
        return loss + CONCEPT_WEIGHT*auxiliary, details
