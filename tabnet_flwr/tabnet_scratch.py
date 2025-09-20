# tabnet_flwr/tabnet_scratch.py
# Pure-PyTorch TabNet (no pytorch-tabnet dependency)
# Implements: Sparsemax, GhostBatchNorm, GLU blocks, Feature/Attentive Transformers, Encoder, Classifier

from __future__ import annotations
from typing import List, Optional, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# Utils: Sparsemax activation
# ----------------------------
class Sparsemax(nn.Module):
    """Sparsemax activation (Martins & Astudillo, 2016).
    Maps logits to a probability simplex with many zeros.
    """

    def forward(self, input: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # Shift for numerical stability
        z = input - input.max(dim=dim, keepdim=True).values
        # Sort z in descending order
        zs = torch.sort(z, dim=dim, descending=True).values
        range = torch.arange(1, zs.size(dim) + 1, device=zs.device, dtype=zs.dtype)
        # Determine k(z)
        # Compute (cumsum(zs) - 1) / range
        cumsum = torch.cumsum(zs, dim=dim)
        rhs = 1 + range * zs
        is_gt = (rhs > cumsum).type(zs.dtype)
        k = torch.sum(is_gt, dim=dim, keepdim=True)
        # Compute tau
        # tau = (sum_{j<=k} z_j - 1) / k
        indices = [slice(None)] * input.dim()
        indices[dim] = slice(0, None)
        k_safe = torch.clamp(k, min=1.0)
        tau = (cumsum.gather(dim, k.long() - 1) - 1) / k_safe
        # Sparsemax output
        out = torch.clamp(z - tau, min=0)
        return out


# ----------------------------
# Ghost Batch Norm
# ----------------------------
class GhostBatchNorm(nn.BatchNorm1d):
    """Ghost Batch Norm splits the batch into 'virtual' chunks and normalizes each separately."""

    def __init__(self, num_features: int, virtual_batch_size: int = 128, momentum: float = 0.02, eps: float = 1e-3):
        super().__init__(num_features, eps=eps, momentum=momentum, affine=True, track_running_stats=True)
        self.virtual_bs = virtual_batch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or x.size(0) <= self.virtual_bs:
            return super().forward(x)
        chunks = torch.chunk(x, math.ceil(x.size(0) / self.virtual_bs), dim=0)
        res = [super(GhostBatchNorm, self).forward(c) for c in chunks]
        return torch.cat(res, dim=0)


# ----------------------------
# GLU Block
# ----------------------------
class GLUBlock(nn.Module):
    """Linear -> BN(GBN) -> (W,V) -> (W * sigmoid(V)) with dropout."""

    def __init__(self, in_features: int, out_features: int, virtual_bs: int, momentum: float, dropout: float):
        super().__init__()
        self.fc = nn.Linear(in_features, 2 * out_features, bias=False)
        self.bn = GhostBatchNorm(2 * out_features, virtual_batch_size=virtual_bs, momentum=momentum)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x = self.bn(x)
        a, b = x.chunk(2, dim=-1)
        x = a * torch.sigmoid(b)
        x = self.dropout(x)
        return x


# ----------------------------
# Feature Transformer (Shared + Decision-specific)
# ----------------------------
class FeatureTransformer(nn.Module):
    """Stack of GLU blocks. First block takes raw dim (or n_d) -> n_d. Subsequent are residual GLU blocks."""

    def __init__(self, input_dim: int, n_d: int, n_glu: int, virtual_bs: int, momentum: float, dropout: float, shared: Optional[nn.Module] = None):
        super().__init__()
        self.shared = shared
        first_in = input_dim if shared is None else n_d
        self.blocks = nn.ModuleList()
        # The first block
        self.blocks.append(GLUBlock(first_in, n_d, virtual_bs, momentum, dropout))
        # Additional blocks (with residuals)
        for _ in range(n_glu - 1):
            self.blocks.append(GLUBlock(n_d, n_d, virtual_bs, momentum, dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.shared is not None:
            x = self.shared(x)
        out = self.blocks[0](x)
        for blk in self.blocks[1:]:
            res = out
            out = blk(out)
            out = (out + res) * math.sqrt(0.5)  # residual scaling
        return out


# ----------------------------
# Attentive Transformer (to produce sparse feature mask)
# ----------------------------
class AttentiveTransformer(nn.Module):
    def __init__(self, n_d: int, input_dim: int, virtual_bs: int, momentum: float):
        super().__init__()
        self.fc = nn.Linear(n_d, input_dim, bias=False)
        self.bn = GhostBatchNorm(input_dim, virtual_batch_size=virtual_bs, momentum=momentum)
        self.sparsemax = Sparsemax()

    def forward(self, prior: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # a: decision step features (n_d)
        x = self.fc(a)
        x = self.bn(x)
        x = x * prior
        return self.sparsemax(x, dim=-1)


# ----------------------------
# Embedding for categorical features
# ----------------------------
class EmbeddingGenerator(nn.Module):
    """Embeds categorical columns and concatenates with remaining numerical features.
    Inputs:
      - cat_idxs: indices of categorical columns within the raw input order
      - cat_dims: number of unique values per categorical column
      - cat_emb_dim: per-column embedding sizes (or a single int)
    """

    def __init__(self, input_dim: int, cat_idxs: List[int], cat_dims: List[int], cat_emb_dim: List[int] | int):
        super().__init__()
        self.cat_idxs = list(cat_idxs) if cat_idxs is not None else []
        self.num_idxs = [i for i in range(input_dim) if i not in self.cat_idxs]
        if isinstance(cat_emb_dim, int):
            self.cat_emb_dim = [cat_emb_dim] * len(self.cat_idxs)
        else:
            self.cat_emb_dim = list(cat_emb_dim)

        self.embeddings = nn.ModuleList()
        for dim, emb in zip(cat_dims, self.cat_emb_dim):
            emb = max(1, int(emb))
            self.embeddings.append(nn.Embedding(num_embeddings=int(dim), embedding_dim=emb))

        self.output_dim = len(self.num_idxs) + sum(self.cat_emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, input_dim) with integer values at cat_idxs (already label-encoded)
        if not self.cat_idxs:
            return x  # all numerical

        num = x[:, self.num_idxs] if self.num_idxs else x.new_zeros((x.size(0), 0))
        cats = []
        for i, ci in enumerate(self.cat_idxs):
            # Ensure long dtype for embedding indices
            cats.append(self.embeddings[i](x[:, ci].long()))
        cat_concat = torch.cat(cats, dim=1) if len(cats) > 0 else x.new_zeros((x.size(0), 0))
        return torch.cat([num, cat_concat], dim=1)


# ----------------------------
# TabNet Encoder
# ----------------------------
class TabNetEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_d: int = 32,
        n_a: int = 32,
        n_steps: int = 5,
        gamma: float = 1.5,
        n_shared: int = 2,
        n_independent: int = 2,
        virtual_bs: int = 128,
        momentum: float = 0.02,
        dropout: float = 0.1,
        cat_idxs: Optional[List[int]] = None,
        cat_dims: Optional[List[int]] = None,
        cat_emb_dim: Optional[List[int] | int] = None,
        mask_type: str = "sparsemax",
    ):
        super().__init__()

        assert mask_type in ("sparsemax",), "Only 'sparsemax' is implemented here."

        # Embedding module (no-op if no categorical features)
        self.embedder = EmbeddingGenerator(
            input_dim=input_dim,
            cat_idxs=cat_idxs or [],
            cat_dims=cat_dims or [],
            cat_emb_dim=cat_emb_dim or 1,
        )
        self.post_embed_dim = self.embedder.output_dim

        # Shared feature transformer (optional)
        self.shared = None
        if n_shared > 0:
            blocks = []
            # One GLU to go from raw_dim -> n_d
            blocks.append(GLUBlock(self.post_embed_dim, n_d, virtual_bs, momentum, dropout))
            # Additional shared GLUs over n_d
            for _ in range(n_shared - 1):
                blocks.append(GLUBlock(n_d, n_d, virtual_bs, momentum, dropout))
            self.shared = nn.Sequential(*blocks)

        # Decision-specific transformers for each step
        self.steps = nn.ModuleList([
            FeatureTransformer(
                input_dim=self.post_embed_dim,
                n_d=n_d,
                n_glu=n_independent if self.shared is None else n_independent,
                virtual_bs=virtual_bs,
                momentum=momentum,
                dropout=dropout,
                shared=self.shared if self.shared is not None else None,
            )
            for _ in range(n_steps)
        ])

        self.attentive = nn.ModuleList([
            AttentiveTransformer(n_d=n_a, input_dim=self.post_embed_dim, virtual_bs=virtual_bs, momentum=momentum)
            for _ in range(n_steps)
        ])

        self.n_steps = n_steps
        self.n_d, self.n_a = n_d, n_a
        self.gamma = gamma
        self.mask_type = mask_type
        self.initial_bn = GhostBatchNorm(self.post_embed_dim, virtual_bs, momentum)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, input_dim)
        x = self.embedder(x)
        x = self.initial_bn(x)

        B, D = x.size()
        prior = torch.ones(B, D, device=x.device)
        M_loss = 0.0
        out_agg = 0.0

        a = torch.zeros(B, self.n_a, device=x.device)  # initial decision representation

        for step in range(self.n_steps):
            # Apply mask to input features
            M = self.attentive[step](prior, a)  # (B, D), sparsemax over features
            masked_x = M * x

            # Decision step feature transformer → shared + decision blocks
            d = self.steps[step](masked_x)  # (B, n_d)

            # Aggregate output
            out_agg = out_agg + d

            # Update the prior (encourage diversity of feature usage)
            prior = self.gamma * (prior - M)

            # Prepare attention input for next step (use n_a path = n_d typically)
            a = d

            # Sparsity regularization term (encourage sparse masks)
            M_loss = M_loss + torch.mean(torch.sum(M * torch.log(M + 1e-15), dim=1))

        return out_agg, M_loss / self.n_steps


# ----------------------------
# Classifier on top of the encoder
# ----------------------------
class TabNetClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        n_d: int = 32,
        n_a: int = 32,
        n_steps: int = 5,
        gamma: float = 1.5,
        n_shared: int = 2,
        n_independent: int = 2,
        virtual_bs: int = 128,
        momentum: float = 0.02,
        dropout: float = 0.1,
        cat_idxs: Optional[List[int]] = None,
        cat_dims: Optional[List[int]] = None,
        cat_emb_dim: Optional[List[int] | int] = None,
        mask_type: str = "sparsemax",
    ):
        super().__init__()
        self.encoder = TabNetEncoder(
            input_dim=input_dim,
            n_d=n_d,
            n_a=n_a,
            n_steps=n_steps,
            gamma=gamma,
            n_shared=n_shared,
            n_independent=n_independent,
            virtual_bs=virtual_bs,
            momentum=momentum,
            dropout=dropout,
            cat_idxs=cat_idxs,
            cat_dims=cat_dims,
            cat_emb_dim=cat_emb_dim,
            mask_type=mask_type,
        )
        self.head = nn.Linear(n_d, n_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, m_loss = self.encoder(x)
        logits = self.head(h)
        return logits, m_loss
