import numpy as np
import pandas as pd

from spectra_translator.analysis.representatives import (
    select_best_family,
    select_representative_sample,
    select_representative_seed,
)


def test_direction_specific_family_and_representative_selection():
    table = pd.DataFrame(
        [
            {"direction": direction, "model": model, "seed": seed, "rmse": base + 0.001 * (seed - 42)}
            for direction, winner in (
                ("ir_to_raman", "selfies_cross_st"),
                ("raman_to_ir", "fp_st"),
            )
            for model, base in (
                ("selfies_cross_st", 0.02 if winner == "selfies_cross_st" else 0.04),
                ("fp_st", 0.02 if winner == "fp_st" else 0.04),
            )
            for seed in (42, 43, 44)
        ]
    )
    winners = select_best_family(table).set_index("direction")
    assert winners.loc["ir_to_raman", "model"] == "selfies_cross_st"
    assert winners.loc["raman_to_ir", "model"] == "fp_st"
    block = table[(table.direction == "ir_to_raman") & (table.model == "selfies_cross_st")]
    assert select_representative_seed(block) == 43
    sample, median = select_representative_sample(np.asarray([0.01, 0.03, 0.02]))
    assert sample == 2
    assert median == 0.02
