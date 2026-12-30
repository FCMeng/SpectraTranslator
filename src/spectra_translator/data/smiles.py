from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Literal

import numpy as np


TOKEN_RE = re.compile(r"(\[[^\]]+\]|Br|Cl|%\d{2}|.)")
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
CLS_TOKEN = "<cls>"


@dataclass(frozen=True)
class SmilesTokenizer:
    token_to_id: dict[str, int]
    max_length: int = 128
    sequence_representation: Literal["smiles", "selfies", "formula"] = "smiles"

    @classmethod
    def fit(
        cls,
        smiles: Iterable[str],
        max_length: int = 128,
        sequence_representation: str = "smiles",
        vocabulary_size: int | None = None,
    ) -> "SmilesTokenizer":
        representation = normalize_sequence_representation(sequence_representation)
        token_to_id = _fit_token_to_id(smiles, representation, vocabulary_size=vocabulary_size)
        return cls(token_to_id=token_to_id, max_length=max_length, sequence_representation=representation)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SmilesTokenizer":
        token_to_id = config.get("token_to_id") or config.get("vocab")
        if not token_to_id:
            raise ValueError("SMILES tokenizer config must include token_to_id for external evaluation.")
        representation = normalize_sequence_representation(
            config.get("sequence_representation", config.get("representation", "smiles"))
        )
        return cls(
            token_to_id={str(key): int(value) for key, value in token_to_id.items()},
            max_length=int(config.get("max_length", 128)),
            sequence_representation=representation,
        )

    def to_config(self) -> dict[str, Any]:
        return {
            "token_to_id": dict(self.token_to_id),
            "max_length": int(self.max_length),
            "sequence_representation": self.sequence_representation,
            "tokenizer_type": self.sequence_representation,
        }

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def encode(self, smiles: str) -> tuple[np.ndarray, np.ndarray]:
        ids = [self.token_to_id[CLS_TOKEN]]
        ids.extend(
            self.token_to_id.get(tok, self.token_to_id[UNK_TOKEN])
            for tok in tokenize_molecular_sequence(smiles, self.sequence_representation)
        )
        ids = ids[: self.max_length]
        mask = [1] * len(ids)
        pad = self.max_length - len(ids)
        if pad > 0:
            ids.extend([self.token_to_id[PAD_TOKEN]] * pad)
            mask.extend([0] * pad)
        return np.asarray(ids, dtype=np.int64), np.asarray(mask, dtype=np.float32)

    def token_count(self, smiles: str) -> int:
        return 1 + len(tokenize_molecular_sequence(smiles, self.sequence_representation))


@dataclass(frozen=True)
class SelfiesTokenizer(SmilesTokenizer):
    sequence_representation: Literal["selfies"] = "selfies"

    @classmethod
    def fit(
        cls,
        smiles: Iterable[str],
        max_length: int = 128,
        sequence_representation: str = "selfies",
        vocabulary_size: int | None = None,
    ) -> "SelfiesTokenizer":
        representation = normalize_sequence_representation(sequence_representation)
        if representation != "selfies":
            raise ValueError("SelfiesTokenizer only supports sequence_representation='selfies'.")
        return cls(
            token_to_id=_fit_token_to_id(smiles, "selfies", vocabulary_size=vocabulary_size),
            max_length=max_length,
            sequence_representation="selfies",
        )

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SelfiesTokenizer":
        token_to_id = config.get("token_to_id") or config.get("vocab")
        if not token_to_id:
            raise ValueError("SELFIES tokenizer config must include token_to_id for external evaluation.")
        representation = normalize_sequence_representation(
            config.get("sequence_representation", config.get("representation", "selfies"))
        )
        if representation != "selfies":
            raise ValueError("SelfiesTokenizer only supports sequence_representation='selfies'.")
        return cls(
            token_to_id={str(key): int(value) for key, value in token_to_id.items()},
            max_length=int(config.get("max_length", 128)),
            sequence_representation="selfies",
        )


@dataclass(frozen=True)
class FormulaTokenizer(SmilesTokenizer):
    sequence_representation: Literal["formula"] = "formula"

    @classmethod
    def fit(
        cls,
        smiles: Iterable[str],
        max_length: int = 128,
        sequence_representation: str = "formula",
        vocabulary_size: int | None = None,
    ) -> "FormulaTokenizer":
        representation = normalize_sequence_representation(sequence_representation)
        if representation != "formula":
            raise ValueError("FormulaTokenizer only supports sequence_representation='formula'.")
        return cls(
            token_to_id=_fit_token_to_id(smiles, "formula", vocabulary_size=vocabulary_size),
            max_length=max_length,
            sequence_representation="formula",
        )

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FormulaTokenizer":
        token_to_id = config.get("token_to_id") or config.get("vocab")
        if not token_to_id:
            raise ValueError("Formula tokenizer config must include token_to_id for external evaluation.")
        return cls(
            token_to_id={str(key): int(value) for key, value in token_to_id.items()},
            max_length=int(config.get("max_length", 128)),
            sequence_representation="formula",
        )

def _fit_token_to_id(
    smiles: Iterable[str], sequence_representation: str, vocabulary_size: int | None = None
) -> dict[str, int]:
    tokens = sorted(
        {
            tok
            for smi in smiles
            for tok in tokenize_molecular_sequence(str(smi), sequence_representation)
        }
    )
    token_to_id = {PAD_TOKEN: 0, UNK_TOKEN: 1, CLS_TOKEN: 2}
    token_to_id.update({tok: idx for idx, tok in enumerate(tokens, start=len(token_to_id))})
    if vocabulary_size is not None:
        if len(token_to_id) > vocabulary_size:
            raise ValueError(
                f"Observed vocabulary size {len(token_to_id)} exceeds configured common size {vocabulary_size}."
            )
        while len(token_to_id) < vocabulary_size:
            token = f"<reserved_{len(token_to_id):03d}>"
            token_to_id[token] = len(token_to_id)
    return token_to_id


def tokenize_smiles(smiles: str) -> list[str]:
    return TOKEN_RE.findall(smiles)


def tokenize_selfies(smiles: str) -> list[str]:
    tokens, _ = tokenize_selfies_with_strategy(smiles)
    return tokens


def tokenize_selfies_with_strategy(smiles: str) -> tuple[list[str], str]:
    selfies_module = _import_selfies()
    tried: list[str] = []
    for strategy, candidate in _selfies_smiles_candidates(str(smiles)):
        if candidate in tried:
            continue
        tried.append(candidate)
        try:
            encoded = selfies_module.encoder(candidate)
            return list(selfies_module.split_selfies(encoded)), strategy
        except Exception:
            continue
    raise ValueError(f"Could not convert SMILES to SELFIES for tokenization: {smiles!r}; tried={tried!r}")


def _selfies_smiles_candidates(smiles: str) -> list[tuple[str, str]]:
    candidates = [("original", smiles)]
    canonical = _canonicalize_for_selfies(smiles)
    if canonical:
        candidates.append(("rdkit_canonical_isomeric", canonical))
    without_directional_bonds = smiles.replace("\\", "").replace("/", "")
    if without_directional_bonds != smiles:
        candidates.append(("directional_bonds_removed", without_directional_bonds))
        stripped_canonical = _canonicalize_for_selfies(without_directional_bonds)
        if stripped_canonical:
            candidates.append(("directional_bonds_removed_rdkit_canonical", stripped_canonical))
    return candidates


def _canonicalize_for_selfies(smiles: str) -> str | None:
    try:
        from rdkit import Chem  # type: ignore[import-not-found]
    except ImportError:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return str(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))


def audit_selfies_conversion(smiles: Iterable[str]) -> dict[str, int]:
    strategies: Counter[str] = Counter()
    for value in smiles:
        _, strategy = tokenize_selfies_with_strategy(str(value))
        strategies[strategy] += 1
    return dict(sorted(strategies.items()))


def tokenize_molecular_sequence(smiles: str, sequence_representation: str = "smiles") -> list[str]:
    representation = normalize_sequence_representation(sequence_representation)
    if representation == "smiles":
        return tokenize_smiles(smiles)
    if representation == "selfies":
        return tokenize_selfies(smiles)
    return tokenize_formula(smiles)


def normalize_sequence_representation(sequence_representation: str) -> Literal["smiles", "selfies", "formula"]:
    representation = str(sequence_representation).lower()
    if representation not in {"smiles", "selfies", "formula"}:
        raise ValueError(
            f"Unknown molecular sequence representation={sequence_representation!r}; expected 'smiles', 'selfies', or 'formula'."
        )
    return representation  # type: ignore[return-value]


def tokenize_formula(smiles: str) -> list[str]:
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise ImportError("Formula tokenization requires RDKit.") from exc
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Could not parse SMILES for formula tokenization: {smiles!r}")
    counts: Counter[str] = Counter(atom.GetSymbol() for atom in Chem.AddHs(mol).GetAtoms())
    tokens: list[str] = []
    for element in sorted(counts):
        tokens.extend((f"element:{element}", f"count:{counts[element]}"))
    return tokens


def _import_selfies() -> Any:
    try:
        import selfies  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "SELFIES tokenization requires the optional 'selfies' package. "
            "Install spectra-translator with the qme14s extra or add selfies to the cluster environment."
        ) from exc
    return selfies
