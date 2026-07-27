"""GSE-Net physical-residual spectral model."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import GIIRS_CHANNELS, GIIRS_WAVENUMBERS, TAB_FEATURES


@dataclass(frozen=True)
class ModelConfig:
    gcn_hidden: int = 128
    gat_hidden: int = 128
    spectral_dim: int = 32
    tab_hidden: int = 32
    dropout: float = 0.05
    attention_heads: int = 4
    position_dim: int = 8
    wavenumber_threshold: float = 2.5
    residual_scale_init: float = 0.1
    ensemble_size: int = 32
    num_classes: int = 4


def _sinusoidal_embedding(positions: torch.Tensor, dimension: int) -> torch.Tensor:
    if dimension <= 0:
        raise ValueError("position_dim must be positive")
    half = dimension // 2
    divisor = torch.exp(
        torch.arange(half, dtype=torch.float32)
        * (-math.log(10000.0) / max(half, 1))
    )
    angles = positions.unsqueeze(1) * divisor.unsqueeze(0)
    embedding = torch.zeros(positions.shape[0], dimension, dtype=torch.float32)
    embedding[:, :half] = torch.sin(angles)
    embedding[:, half : 2 * half] = torch.cos(angles)
    return embedding


def _physical_graph(
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if threshold <= 0:
        raise ValueError("wavenumber_threshold must be positive")
    coordinates = torch.tensor(GIIRS_WAVENUMBERS, dtype=torch.float32)
    distance = (coordinates[:, None] - coordinates[None, :]).abs()
    adjacency = torch.where(
        distance <= threshold,
        1.0 / (1.0 + distance),
        torch.zeros_like(distance),
    )
    degree = adjacency.sum(dim=1).clamp_min(1e-6).pow(-0.5)
    normalized = degree[:, None] * adjacency * degree[None, :]

    neighbors = [torch.nonzero(row > 0, as_tuple=False).flatten() for row in adjacency]
    max_degree = max(int(item.numel()) for item in neighbors)
    neighbor_index = torch.zeros(len(neighbors), max_degree, dtype=torch.long)
    neighbor_mask = torch.zeros(len(neighbors), max_degree, dtype=torch.bool)
    neighbor_weight = torch.zeros(len(neighbors), max_degree, dtype=torch.float32)
    for node, indices in enumerate(neighbors):
        count = int(indices.numel())
        neighbor_index[node, :count] = indices
        neighbor_mask[node, :count] = True
        neighbor_weight[node, :count] = adjacency[node, indices]
    return normalized, neighbor_index, neighbor_mask, neighbor_weight


class GraphConv(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, values: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        return torch.matmul(adjacency, torch.matmul(values, self.weight)) + self.bias


class LocalGraphAttention(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        heads: int,
        neighbor_index: torch.Tensor,
        neighbor_mask: torch.Tensor,
        neighbor_weight: torch.Tensor,
        dropout: float,
    ) -> None:
        super().__init__()
        if heads < 1 or out_features % heads != 0:
            raise ValueError("gat_hidden must be divisible by attention_heads")
        self.heads = heads
        self.head_dim = out_features // heads
        self.projection = nn.Linear(in_features, out_features, bias=False)
        self.attention = nn.Parameter(torch.empty(heads, 2 * self.head_dim))
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.LeakyReLU(0.2)
        self.register_buffer("neighbor_index", neighbor_index)
        self.register_buffer("neighbor_mask", neighbor_mask)
        self.register_buffer("neighbor_weight", neighbor_weight)
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.attention)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        projected = self.projection(values)
        batch, channels, _ = projected.shape
        degree = self.neighbor_index.shape[1]
        projected = projected.view(batch, channels, self.heads, self.head_dim)

        gather_index = (
            self.neighbor_index.unsqueeze(0)
            .unsqueeze(-1)
            .unsqueeze(-1)
            .expand(batch, -1, -1, self.heads, self.head_dim)
        )
        expanded = projected.unsqueeze(2).expand(
            batch, channels, degree, self.heads, self.head_dim
        )
        neighbor_values = torch.gather(expanded, 1, gather_index)
        center_values = projected.unsqueeze(2).expand_as(neighbor_values)

        pairs = torch.cat([center_values, neighbor_values], dim=-1)
        scores = self.activation(
            torch.einsum("bcdhk,hk->bcdh", pairs, self.attention)
        )
        scores = scores + torch.log(
            self.neighbor_weight.unsqueeze(0).unsqueeze(-1) + 1e-6
        )
        scores = scores.masked_fill(
            ~self.neighbor_mask.unsqueeze(0).unsqueeze(-1),
            float("-inf"),
        )
        weights = self.dropout(torch.softmax(scores, dim=2))
        result = (weights.unsqueeze(-1) * neighbor_values).sum(dim=2)
        return result.reshape(batch, channels, self.heads * self.head_dim)


def _inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError("residual_scale_init must be positive")
    return math.log(math.expm1(value))


class PhysicalResidualCompressor(nn.Module):
    """149 channels -> local physical correction -> 32-dimensional embedding."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        adjacency, neighbor_index, neighbor_mask, neighbor_weight = _physical_graph(
            config.wavenumber_threshold
        )
        self.register_buffer("adjacency", adjacency)

        positions = torch.tensor(GIIRS_WAVENUMBERS, dtype=torch.float32)
        positions = (positions - positions.min()) / (positions.max() - positions.min())
        positions = positions * float(len(GIIRS_CHANNELS) - 1)
        self.register_buffer(
            "position_embedding",
            _sinusoidal_embedding(positions, config.position_dim),
        )

        graph_input = 1 + config.position_dim
        self.gcn1 = GraphConv(graph_input, config.gcn_hidden)
        self.gcn2 = GraphConv(config.gcn_hidden, config.gcn_hidden)
        self.norm1 = nn.LayerNorm(config.gcn_hidden)
        self.norm2 = nn.LayerNorm(config.gcn_hidden)
        self.attention = LocalGraphAttention(
            config.gcn_hidden,
            config.gat_hidden,
            config.attention_heads,
            neighbor_index,
            neighbor_mask,
            neighbor_weight,
            config.dropout,
        )
        self.skip = (
            nn.Linear(config.gcn_hidden, config.gat_hidden)
            if config.gcn_hidden != config.gat_hidden
            else nn.Identity()
        )
        self.attention_norm = nn.LayerNorm(config.gat_hidden)
        self.dropout = nn.Dropout(config.dropout)
        self.delta_head = nn.Linear(config.gat_hidden, 1)
        self.residual_scale_raw = nn.Parameter(
            torch.tensor(
                _inverse_softplus(config.residual_scale_init),
                dtype=torch.float32,
            )
        )
        self.global_readout = nn.Sequential(
            nn.Linear(len(GIIRS_CHANNELS), 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(256, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(192, config.spectral_dim),
        )

    @property
    def residual_scale(self) -> torch.Tensor:
        return F.softplus(self.residual_scale_raw)

    def forward(self, spectrum: torch.Tensor) -> torch.Tensor:
        expected = len(GIIRS_CHANNELS)
        if spectrum.ndim != 2 or spectrum.shape[1] != expected:
            raise ValueError(
                f"Expected spectral input with shape (batch, {expected}), "
                f"got {tuple(spectrum.shape)}"
            )
        positions = self.position_embedding.unsqueeze(0).expand(
            spectrum.shape[0], -1, -1
        )
        nodes = torch.cat([spectrum.unsqueeze(-1), positions], dim=-1)
        nodes = self.dropout(F.gelu(self.norm1(self.gcn1(nodes, self.adjacency))))
        nodes = self.dropout(F.gelu(self.norm2(self.gcn2(nodes, self.adjacency))))
        skip = self.skip(nodes)
        nodes = self.attention_norm(self.attention(nodes) + skip)
        nodes = self.dropout(F.gelu(nodes))
        correction = torch.tanh(self.delta_head(nodes).squeeze(-1))
        refined = spectrum + self.residual_scale * correction
        return self.global_readout(refined)


class FiLM(nn.Module):
    def __init__(self, condition_dim: int, target_dim: int) -> None:
        super().__init__()
        self.scale = nn.Sequential(nn.Linear(condition_dim, target_dim), nn.Sigmoid())
        self.shift = nn.Linear(condition_dim, target_dim)

    def forward(self, target: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.scale(condition) * target + self.shift(condition)


class BatchEnsembleLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, ensemble_size: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.input_scale = nn.Parameter(torch.empty(ensemble_size, in_features))
        self.output_scale = nn.Parameter(torch.empty(ensemble_size, out_features))
        self.bias = nn.Parameter(torch.empty(ensemble_size, out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = self.in_features**-0.5
        nn.init.uniform_(self.weight, -bound, bound)
        with torch.no_grad():
            self.input_scale.bernoulli_(0.5).mul_(2).add_(-1)
            self.output_scale.bernoulli_(0.5).mul_(2).add_(-1)
            shared_bias = torch.empty(
                self.bias.shape[-1],
                dtype=self.bias.dtype,
                device=self.bias.device,
            )
            nn.init.uniform_(shared_bias, -bound, bound)
            self.bias.copy_(shared_bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 3:
            raise ValueError("BatchEnsembleLinear expects (batch, ensemble, features)")
        values = values * self.input_scale
        values = torch.matmul(values, self.weight.T)
        return values * self.output_scale + self.bias


class GSENet(nn.Module):
    """Physical-residual GSE-Net classifier."""

    def __init__(self, config: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.config = config
        self.compressor = PhysicalResidualCompressor(config)
        self.tab_encoder = nn.Sequential(
            nn.Linear(len(TAB_FEATURES), config.tab_hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )
        self.tab_to_spectral = FiLM(config.tab_hidden, config.spectral_dim)
        self.spectral_to_tab = FiLM(config.spectral_dim, config.tab_hidden)
        fused_dim = config.spectral_dim + config.tab_hidden
        self.head1 = BatchEnsembleLinear(fused_dim, 128, config.ensemble_size)
        self.head2 = BatchEnsembleLinear(
            128, config.num_classes, config.ensemble_size
        )
        self.head_dropout = nn.Dropout(config.dropout)

    def forward(
        self, giirs_spectrum: torch.Tensor, tabular_features: torch.Tensor
    ) -> torch.Tensor:
        if tabular_features.ndim != 2 or tabular_features.shape[1] != len(
            TAB_FEATURES
        ):
            raise ValueError(
                f"Expected tabular input with shape (batch, {len(TAB_FEATURES)}), "
                f"got {tuple(tabular_features.shape)}"
            )
        spectral = self.compressor(giirs_spectrum)
        tabular = self.tab_encoder(tabular_features)
        spectral_modulated = self.tab_to_spectral(spectral, tabular)
        tabular_modulated = self.spectral_to_tab(tabular, spectral)
        fused = torch.cat([spectral_modulated, tabular_modulated], dim=1)
        fused = fused.unsqueeze(1).expand(-1, self.config.ensemble_size, -1)
        fused = self.head_dropout(F.relu(self.head1(fused)))
        return self.head2(fused)


__all__ = ["GSENet", "ModelConfig"]
