from __future__ import annotations

import math

import torch
from torch import nn

from spectra_translator.models.baseline import MLP, build_output_activation


class Patchify1D(nn.Module):
    def __init__(self, spectrum_length: int, patch_size: int, hidden_dim: int):
        super().__init__()
        self.spectrum_length = spectrum_length
        self.patch_size = patch_size
        self.padded_length = int(math.ceil(spectrum_length / patch_size) * patch_size)
        self.num_patches = self.padded_length // patch_size
        self.proj = nn.Linear(patch_size, hidden_dim)
        self.out = nn.Linear(hidden_dim, patch_size)

    def to_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if self.padded_length > self.spectrum_length:
            pad = self.padded_length - self.spectrum_length
            x = torch.nn.functional.pad(x, (0, pad))
        patches = x.view(x.size(0), self.num_patches, self.patch_size)
        return self.proj(patches)

    def from_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        patches = self.out(tokens)
        spectrum = patches.reshape(tokens.size(0), self.padded_length)
        return spectrum[:, : self.spectrum_length]


class PositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros(1, max_len, hidden_dim))
        nn.init.trunc_normal_(self.embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.embedding[:, : x.size(1)]


class PatchTransformerTranslator(nn.Module):
    def __init__(
        self,
        spectrum_length: int,
        structure_dim: int,
        patch_size: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        ff_dim: int,
        dropout: float,
        structure_hidden: list[int],
        input_mode: str = "spectrum_structure",
        output_activation: str = "softplus",
    ):
        super().__init__()
        if input_mode not in {"spectrum_structure", "spectrum_only"}:
            raise ValueError(f"Unknown patch_transformer input_mode: {input_mode}")
        self.input_mode = input_mode
        self.patch = Patchify1D(spectrum_length, patch_size, hidden_dim)
        if input_mode == "spectrum_structure" and structure_dim <= 0:
            raise ValueError("patch_transformer requires fingerprint/descriptors structure features.")
        self.structure_encoder = (
            MLP(structure_dim, structure_hidden, out_dim=hidden_dim, dropout=dropout)
            if input_mode == "spectrum_structure"
            else None
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        token_count = self.patch.num_patches + (2 if input_mode == "spectrum_structure" else 1)
        self.position = PositionalEmbedding(token_count, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.output_activation = build_output_activation(output_activation)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, source: torch.Tensor, structure: torch.Tensor) -> torch.Tensor:
        patch_tokens = self.patch.to_tokens(source)
        cls_token = self.cls_token.expand(source.size(0), -1, -1)
        if self.structure_encoder is None:
            tokens = torch.cat([cls_token, patch_tokens], dim=1)
            patch_start = 1
        else:
            structure_token = self.structure_encoder(structure).unsqueeze(1)
            tokens = torch.cat([cls_token, structure_token, patch_tokens], dim=1)
            patch_start = 2
        tokens = self.position(tokens)
        tokens = self.norm(self.encoder(tokens))
        return self.output_activation(self.patch.from_tokens(tokens[:, patch_start:]))


class SmilesEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        ff_dim: int,
        dropout: float,
        max_length: int,
    ):
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("SMILES encoder requires a positive vocab_size.")
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.position = PositionalEmbedding(max_length, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        empty = mask.sum(dim=1) <= 0
        if empty.any():
            mask = mask.clone()
            mask[empty, 0] = 1
        x = self.position(self.embedding(tokens))
        x = self.encoder(x, src_key_padding_mask=mask <= 0)
        out = self.norm(x[:, 0])
        if empty.any():
            out = out.masked_fill(empty.unsqueeze(1), 0.0)
        return out


class SmilesTokenEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        ff_dim: int,
        dropout: float,
        max_length: int,
    ):
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("SMILES token encoder requires a positive vocab_size.")
        if num_layers < 0:
            raise ValueError("SMILES token encoder requires num_layers >= 0.")
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.position = PositionalEmbedding(max_length, hidden_dim)
        if num_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            self.encoder: nn.Module = nn.TransformerEncoder(layer, num_layers=num_layers)
        else:
            self.encoder = nn.Identity()
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        empty = mask.sum(dim=1) <= 0
        if empty.any():
            mask = mask.clone()
            mask[empty, 0] = 1
        x = self.position(self.embedding(tokens))
        if isinstance(self.encoder, nn.TransformerEncoder):
            x = self.encoder(x, src_key_padding_mask=mask <= 0)
        else:
            x = self.encoder(x)
        x = self.norm(x)
        if empty.any():
            x = x.masked_fill(empty.view(-1, 1, 1), 0.0)
        return x


class PatchStructureFusionTranslator(nn.Module):
    def __init__(
        self,
        spectrum_length: int,
        structure_dim: int,
        patch_size: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        ff_dim: int,
        dropout: float,
        structure_hidden: list[int],
        structure_source: str,
        fusion: str,
        smiles_vocab_size: int = 0,
        smiles_max_length: int = 128,
        smiles_layers: int = 4,
        gate_init: float = -4.0,
        output_activation: str = "softplus",
    ):
        super().__init__()
        if structure_source not in {"fingerprint", "smiles"}:
            raise ValueError(f"Unknown patch structure_source: {structure_source}")
        if fusion not in {"token", "gated_add"}:
            raise ValueError(f"Unknown patch fusion: {fusion}")
        self.structure_source = structure_source
        self.fusion = fusion
        self.patch = Patchify1D(spectrum_length, patch_size, hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        if structure_source == "fingerprint":
            if structure_dim <= 0:
                raise ValueError("Fingerprint Patch fusion requires structure_dim > 0.")
            self.structure_encoder: nn.Module = MLP(structure_dim, structure_hidden, out_dim=hidden_dim, dropout=dropout)
        else:
            self.structure_encoder = SmilesEncoder(
                vocab_size=smiles_vocab_size,
                hidden_dim=hidden_dim,
                num_layers=smiles_layers,
                num_heads=num_heads,
                ff_dim=ff_dim,
                dropout=dropout,
                max_length=smiles_max_length,
            )

        token_count = self.patch.num_patches + (2 if fusion == "token" else 1)
        self.position = PositionalEmbedding(token_count, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.output_activation = build_output_activation(output_activation)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(
        self,
        source: torch.Tensor,
        structure: torch.Tensor | None = None,
        smiles_tokens: torch.Tensor | None = None,
        smiles_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        patch_tokens = self.patch.to_tokens(source)
        structure_embedding = self._encode_structure(
            structure=structure,
            smiles_tokens=smiles_tokens,
            smiles_mask=smiles_mask,
        )
        cls_token = self.cls_token.expand(source.size(0), -1, -1)
        if self.fusion == "token":
            tokens = torch.cat([cls_token, structure_embedding.unsqueeze(1), patch_tokens], dim=1)
            patch_start = 2
        else:
            gate = torch.sigmoid(self.gate)
            tokens = torch.cat([cls_token, patch_tokens + gate * structure_embedding.unsqueeze(1)], dim=1)
            patch_start = 1
        tokens = self.position(tokens)
        tokens = self.norm(self.encoder(tokens))
        return self.output_activation(self.patch.from_tokens(tokens[:, patch_start:]))

    def _encode_structure(
        self,
        structure: torch.Tensor | None,
        smiles_tokens: torch.Tensor | None,
        smiles_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.structure_source == "fingerprint":
            if structure is None:
                raise ValueError("Fingerprint Patch fusion requires structure tensor.")
            return self.structure_encoder(structure)
        if smiles_tokens is None or smiles_mask is None:
            raise ValueError("SMILES Patch fusion requires smiles_tokens and smiles_mask.")
        return self.structure_encoder(smiles_tokens, smiles_mask)


class PatchSmilesCrossTokenTranslator(nn.Module):
    def __init__(
        self,
        spectrum_length: int,
        patch_size: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        ff_dim: int,
        dropout: float,
        smiles_vocab_size: int,
        smiles_max_length: int = 128,
        smiles_layers: int = 2,
        output_activation: str = "softplus",
    ):
        super().__init__()
        self.patch = Patchify1D(spectrum_length, patch_size, hidden_dim)
        self.smiles_encoder = SmilesTokenEncoder(
            vocab_size=smiles_vocab_size,
            hidden_dim=hidden_dim,
            num_layers=smiles_layers,
            num_heads=num_heads,
            ff_dim=ff_dim,
            dropout=dropout,
            max_length=smiles_max_length,
        )
        self.position = PositionalEmbedding(self.patch.num_patches, hidden_dim)
        self.blocks = nn.ModuleList(
            [CrossAttentionBlock(hidden_dim, num_heads, ff_dim, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.output_activation = build_output_activation(output_activation)

    def forward(self, source: torch.Tensor, smiles_tokens: torch.Tensor, smiles_mask: torch.Tensor) -> torch.Tensor:
        if smiles_tokens is None or smiles_mask is None:
            raise ValueError("SMILES cross-token fusion requires smiles_tokens and smiles_mask.")
        patch_tokens = self.position(self.patch.to_tokens(source))
        smiles_tokens_encoded = self.smiles_encoder(smiles_tokens, smiles_mask)
        for block in self.blocks:
            patch_tokens = block(patch_tokens, smiles_tokens_encoded, smiles_mask)
        return self.output_activation(self.patch.from_tokens(self.norm(patch_tokens)))

    def forward_with_attention(
        self,
        source: torch.Tensor,
        smiles_tokens: torch.Tensor,
        smiles_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if smiles_tokens is None or smiles_mask is None:
            raise ValueError("SMILES cross-token fusion requires smiles_tokens and smiles_mask.")
        patch_tokens = self.position(self.patch.to_tokens(source))
        smiles_tokens_encoded = self.smiles_encoder(smiles_tokens, smiles_mask)
        attention_rows: list[torch.Tensor] = []
        for block in self.blocks:
            patch_tokens, attention = block.forward_with_attention(patch_tokens, smiles_tokens_encoded, smiles_mask)
            attention_rows.append(attention)
        pred = self.output_activation(self.patch.from_tokens(self.norm(patch_tokens)))
        if attention_rows:
            attention_stack = torch.stack(attention_rows, dim=1)
        else:
            attention_stack = torch.empty(
                source.size(0),
                0,
                0,
                self.patch.num_patches,
                smiles_tokens.size(1),
                device=source.device,
                dtype=source.dtype,
            )
        return pred, attention_stack


class CompositionTokenEncoder(nn.Module):
    def __init__(
        self,
        composition_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        ff_dim: int,
        dropout: float,
        max_length: int,
        mask_mode: str = "all",
        include_cls: bool = False,
    ):
        super().__init__()
        if composition_dim <= 0:
            raise ValueError("Composition token encoder requires composition_dim > 0.")
        if max_length < composition_dim:
            raise ValueError(
                f"composition_max_length={max_length} is smaller than composition_dim={composition_dim}; "
                "increase sequence_max_length/composition_max_length."
            )
        if num_layers < 0:
            raise ValueError("Composition token encoder requires num_layers >= 0.")
        if mask_mode not in {"all", "nonzero"}:
            raise ValueError(f"Unknown composition mask_mode={mask_mode!r}; expected all or nonzero.")
        self.composition_dim = composition_dim
        self.max_length = max_length
        self.mask_mode = mask_mode
        self.include_cls = include_cls
        self.element_embedding = nn.Embedding(max_length, hidden_dim)
        self.value_projection = nn.Linear(1, hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim)) if include_cls else None
        if num_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            self.encoder: nn.Module = nn.TransformerEncoder(layer, num_layers=num_layers)
        else:
            self.encoder = nn.Identity()
        self.norm = nn.LayerNorm(hidden_dim)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, composition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if composition.size(1) != self.composition_dim:
            raise ValueError(
                f"Composition token encoder expected {self.composition_dim} features, got {composition.size(1)}."
            )
        batch_size = composition.size(0)
        slots = torch.arange(self.composition_dim, device=composition.device).unsqueeze(0).expand(batch_size, -1)
        tokens = self.element_embedding(slots) + self.value_projection(composition.unsqueeze(-1))
        if self.mask_mode == "nonzero":
            mask = composition > 0
            empty = mask.sum(dim=1) <= 0
            if empty.any():
                mask = mask.clone()
                mask[empty, 0] = True
        else:
            mask = torch.ones(composition.shape, dtype=torch.bool, device=composition.device)
        if self.cls_token is not None:
            tokens = torch.cat([self.cls_token.expand(batch_size, -1, -1), tokens], dim=1)
            mask = torch.cat([torch.ones((batch_size, 1), dtype=torch.bool, device=composition.device), mask], dim=1)
        if isinstance(self.encoder, nn.TransformerEncoder):
            tokens = self.encoder(tokens, src_key_padding_mask=~mask)
        else:
            tokens = self.encoder(tokens)
        tokens = self.norm(tokens)
        tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
        return tokens, mask.to(dtype=composition.dtype)


class PatchCompositionTokenTranslator(nn.Module):
    """Fuse a pooled composition sequence token with spectral patch tokens."""

    def __init__(
        self,
        spectrum_length: int,
        composition_dim: int,
        patch_size: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        ff_dim: int,
        dropout: float,
        composition_max_length: int = 192,
        composition_layers: int = 2,
        composition_mask_mode: str = "all",
        output_activation: str = "softplus",
    ):
        super().__init__()
        self.patch = Patchify1D(spectrum_length, patch_size, hidden_dim)
        self.composition_encoder = CompositionTokenEncoder(
            composition_dim=composition_dim,
            hidden_dim=hidden_dim,
            num_layers=composition_layers,
            num_heads=num_heads,
            ff_dim=ff_dim,
            dropout=dropout,
            max_length=composition_max_length,
            mask_mode=composition_mask_mode,
            include_cls=True,
        )
        self.spectral_cls = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.position = PositionalEmbedding(self.patch.num_patches + 2, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.output_activation = build_output_activation(output_activation)
        nn.init.trunc_normal_(self.spectral_cls, std=0.02)

    def forward(self, source: torch.Tensor, structure: torch.Tensor) -> torch.Tensor:
        composition_tokens, _ = self.composition_encoder(structure)
        molecular_token = composition_tokens[:, :1]
        spectral_cls = self.spectral_cls.expand(source.size(0), -1, -1)
        tokens = torch.cat([spectral_cls, molecular_token, self.patch.to_tokens(source)], dim=1)
        tokens = self.norm(self.encoder(self.position(tokens)))
        return self.output_activation(self.patch.from_tokens(tokens[:, 2:]))


class PatchFingerprintStructureOnlyTranslator(nn.Module):
    """Decode a target spectrum from a fingerprint and learned spectral queries."""

    def __init__(
        self,
        spectrum_length: int,
        structure_dim: int,
        patch_size: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        ff_dim: int,
        dropout: float,
        structure_hidden: list[int],
        output_activation: str = "softplus",
    ):
        super().__init__()
        if structure_dim <= 0:
            raise ValueError("Fingerprint structure-only model requires structure features.")
        self.patch = Patchify1D(spectrum_length, patch_size, hidden_dim)
        self.structure_encoder = MLP(structure_dim, structure_hidden, out_dim=hidden_dim, dropout=dropout)
        self.queries = nn.Parameter(torch.zeros(1, self.patch.num_patches, hidden_dim))
        self.position = PositionalEmbedding(self.patch.num_patches, hidden_dim)
        self.blocks = nn.ModuleList([CrossAttentionBlock(hidden_dim, num_heads, ff_dim, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.output_activation = build_output_activation(output_activation)
        nn.init.trunc_normal_(self.queries, std=0.02)

    def forward(self, source: torch.Tensor, structure: torch.Tensor) -> torch.Tensor:
        queries = self.position(self.queries.expand(source.size(0), -1, -1))
        molecular_token = self.structure_encoder(structure).unsqueeze(1)
        mask = torch.ones((source.size(0), 1), dtype=source.dtype, device=source.device)
        for block in self.blocks:
            queries = block(queries, molecular_token, mask)
        return self.output_activation(self.patch.from_tokens(self.norm(queries)))


class PatchSmilesStructureOnlyTranslator(nn.Module):
    """Decode a target spectrum from molecular string tokens and learned queries."""

    def __init__(
        self,
        spectrum_length: int,
        patch_size: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        ff_dim: int,
        dropout: float,
        smiles_vocab_size: int,
        smiles_max_length: int = 192,
        smiles_layers: int = 2,
        output_activation: str = "softplus",
    ):
        super().__init__()
        self.patch = Patchify1D(spectrum_length, patch_size, hidden_dim)
        self.smiles_encoder = SmilesTokenEncoder(
            vocab_size=smiles_vocab_size,
            hidden_dim=hidden_dim,
            num_layers=smiles_layers,
            num_heads=num_heads,
            ff_dim=ff_dim,
            dropout=dropout,
            max_length=smiles_max_length,
        )
        self.queries = nn.Parameter(torch.zeros(1, self.patch.num_patches, hidden_dim))
        self.position = PositionalEmbedding(self.patch.num_patches, hidden_dim)
        self.blocks = nn.ModuleList([CrossAttentionBlock(hidden_dim, num_heads, ff_dim, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.output_activation = build_output_activation(output_activation)
        nn.init.trunc_normal_(self.queries, std=0.02)

    def forward(self, source: torch.Tensor, smiles_tokens: torch.Tensor, smiles_mask: torch.Tensor) -> torch.Tensor:
        queries = self.position(self.queries.expand(source.size(0), -1, -1))
        molecular_tokens = self.smiles_encoder(smiles_tokens, smiles_mask)
        for block in self.blocks:
            queries = block(queries, molecular_tokens, smiles_mask)
        return self.output_activation(self.patch.from_tokens(self.norm(queries)))


class CrossAttentionBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, spectrum_tokens: torch.Tensor, molecule_tokens: torch.Tensor, molecule_mask: torch.Tensor) -> torch.Tensor:
        x = self.norm1(spectrum_tokens)
        spectrum_tokens = spectrum_tokens + self.dropout(self.self_attn(x, x, x, need_weights=False)[0])
        x = self.norm2(spectrum_tokens)
        key_padding_mask = molecule_mask <= 0
        spectrum_tokens = spectrum_tokens + self.dropout(
            self.cross_attn(x, molecule_tokens, molecule_tokens, key_padding_mask=key_padding_mask, need_weights=False)[0]
        )
        spectrum_tokens = spectrum_tokens + self.dropout(self.ff(self.norm3(spectrum_tokens)))
        return spectrum_tokens

    def forward_with_attention(
        self,
        spectrum_tokens: torch.Tensor,
        molecule_tokens: torch.Tensor,
        molecule_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.norm1(spectrum_tokens)
        spectrum_tokens = spectrum_tokens + self.dropout(self.self_attn(x, x, x, need_weights=False)[0])
        x = self.norm2(spectrum_tokens)
        key_padding_mask = molecule_mask <= 0
        cross_out, attention = self.cross_attn(
            x,
            molecule_tokens,
            molecule_tokens,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        attention = attention.masked_fill(key_padding_mask[:, None, None, :], 0.0)
        spectrum_tokens = spectrum_tokens + self.dropout(cross_out)
        spectrum_tokens = spectrum_tokens + self.dropout(self.ff(self.norm3(spectrum_tokens)))
        return spectrum_tokens, attention
