from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from spectra_translator.data.dataset import SpectraDataset


def test_structure_scaling_uses_active_training_split(tmp_path: Path):
    n = 6
    dataset = tmp_path / "dataset.npz"
    np.savez_compressed(
        dataset,
        smiles=np.array(["C"] * n, dtype=object),
        canonical_smiles=np.array(["C"] * n, dtype=object),
        ir=np.ones((n, 4), dtype=np.float32),
        raman=np.ones((n, 4), dtype=np.float32),
        frequency=np.arange(4, dtype=np.float32),
        fingerprint=np.empty((n, 0), dtype=np.float32),
        descriptors=np.empty((n, 0), dtype=np.float32),
        train_idx=np.array([0, 1, 2]),
        val_idx=np.array([3]),
        test_idx=np.array([4, 5]),
    )
    feature = tmp_path / "features.npz"
    values = np.array([[0.0], [1.0], [2.0], [50.0], [100.0], [200.0]], dtype=np.float32)
    np.savez_compressed(
        feature,
        fingerprint=np.empty((n, 0), dtype=np.float32),
        descriptors=values,
        standardize=np.asarray(True),
        drop_zero_train_columns=np.asarray(True),
    )
    split = tmp_path / "split.npz"
    np.savez_compressed(split, train_idx=np.array([0, 1]), val_idx=np.array([2]), test_idx=np.array([3, 4, 5]))
    loaded = SpectraDataset(dataset, "test", "ir_to_raman", structure_path=feature, split_indices_path=split)
    expected = (values[[3, 4, 5]] - 0.5) / 0.5
    assert np.allclose(loaded.structure.numpy(), expected)
