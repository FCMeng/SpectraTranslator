from __future__ import annotations

import numpy as np
import pandas as pd

from spectra_translator.analysis.generalization import scaffold_cyclic_acyclic_tables


def test_scaffold_subgroups_separate_empty_scaffold_from_cyclic_molecules():
    absolute = pd.DataFrame(
        [
            {
                "split": "bemis_murcko_scaffold",
                "model": model,
                "direction": "ir_to_raman",
                "seed": seed,
            }
            for seed in range(42, 47)
            for model in ("st", "fp_st")
        ]
    )
    per_sample = {}
    for seed in range(42, 47):
        per_sample[("bemis_murcko_scaffold", "st", "ir_to_raman", seed)] = np.asarray(
            [0.4, 0.2, 0.3]
        )
        per_sample[("bemis_murcko_scaffold", "fp_st", "ir_to_raman", seed)] = np.asarray(
            [0.3, 0.1, 0.25]
        )
    seed_table, effects = scaffold_cyclic_acyclic_tables(
        absolute,
        per_sample,
        np.asarray(["", "c1ccccc1", ""]),
    )
    counts = seed_table.groupby("scaffold_class").n_molecules.max().to_dict()
    assert counts["acyclic_empty_scaffold"] == 2
    assert counts["cyclic_nonempty_scaffold"] == 1
    fp_effects = effects[effects.model == "fp_st"]
    assert set(fp_effects.scaffold_class) == {
        "all",
        "acyclic_empty_scaffold",
        "cyclic_nonempty_scaffold",
    }
    assert (fp_effects.positive_seed_count == 5).all()
