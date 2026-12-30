# SpectraTranslator data archive

Results behind "How much does molecular information add to translation between infrared and Raman spectra?". All spectra are computed harmonic spectra from QMe14S (M. Yuan et al., *J. Phys. Chem. Lett.*, 2025, 16, 3972, DOI: 10.1021/acs.jpclett.5c00839).

File paths are relative to the root of the SpectraTranslator code repository. To rebuild every figure and compact table, unpack this archive in the repository root and run `spectra-assets build --config configs/analysis.yaml`. `DATA_MANIFEST.csv` lists the size and SHA-256 checksum of every file.

## Conventions

- Directions: `ir_to_raman` predicts Raman from IR, and `raman_to_ir` predicts IR from Raman.
- Models: names map to the paper as `st` = ST, `fp_st` = FP-ST, `smiles_cross_st` = SMILESCross-ST, and so on. Matched models share one spectral backbone. "Optimized" in a file name means the individually tuned models of the paper.
- `sample_row` is the position of a molecule in the random test split (0 to 18,421). `dataset_index` is its position among the 184,221 retained molecules. `data/molecules/random_split_test_molecules.csv` links both to the SMILES string and formula.
- Errors are on spectra divided by their own maximum. Global RMSE pools all molecules and bins. Mean molecule-level RMSE averages the RMSE of each molecule. Improvements are positive when the first-named or candidate model has the lower error.
- `carry-forward` marks the individually tuned models used for the holdout and corruption tests.

## Contents

| Path | Contents |
|---|---|
| `data/molecules/` | Test molecules of the random split, and the 5,000-molecule subset with its five randomized SMILES |
| `configs/generated/` | Configuration of all 5,838 training and evaluation runs. Each file matches the hash recorded for its run |
| `outputs/data_audit/` | Counts, frequency grid, normalization, and split checks |
| `outputs/preflight/` | Precision, batch-size, loss, and backbone searches, with training histories of the backbone trials |
| `outputs/tuning/` | All matched and individual tuning trials, selected trials, and invalid trials |
| `outputs/final/` | Validation and test metrics of every seed for the matched and individually tuned models |
| `outputs/generalization/` | Metrics of 1,250 runs on the scaffold split and 24 targeted holdouts |
| `outputs/robustness/` | Metrics of 100 training runs and 2,600 evaluations on clean and corrupted spectra |
| `outputs/analyses/` | Results of each analysis, including the molecule-level tables listed below |
| `outputs/publication_assets/` | Figures, compact tables, and the tables behind the Supporting Information |

## Molecule-level tables

| File under `outputs/analyses/` | One row or array per |
|---|---|
| `information_effects/per_sample_metrics.csv.gz` | Matched model, direction, seed, and test molecule |
| `chemical_resolution/per_molecule_chemical_effects.csv.gz` | Test molecule, direction, and model, with chemical descriptors and gain over ST |
| `candidate_ranking/candidate_ranks.csv.gz` | Ranking query, model, direction, and seed |
| `representative_performance/per_molecule_error_distributions.csv.gz` | Test molecule and direction, five-seed mean RMSE |
| `robustness/per_sample_rmse.npz` | Array named `model__direction__seed__training__profile`, ordered by `sample_row` |
| `inference_ablations/source_zero_per_sample.npz` | Array named `model__direction__seed__metric`, ordered by `sample_row` |

Reading the arrays: the `.npz` files in `outputs/analyses/attention/` and `outputs/analyses/candidate_ranking/` contain text fields that need `numpy.load(..., allow_pickle=True)`. In `source_zero_per_sample.npz` the seed part of each name is written `seed_42`.

Corruption profiles are numbered from weak to strong:

| Profile | Levels |
|---|---|
| `gaussian_*` | Standard deviation, given in the name |
| `baseline_1` to `baseline_4` | Maximum drift 0.02, 0.05, 0.10, 0.20 |
| `shift_1` to `shift_4` | Maximum shift 5, 10, 20, 40 cm⁻¹ |
| `resolution_1` to `resolution_4` | Full width at half maximum 10, 25, 50, 100 cm⁻¹ |
| `spikes_1` to `spikes_4` | 1, 3, 5, 10 spikes |
| `missing_window_1` to `missing_window_4` | Width 50, 100, 250, 500 cm⁻¹ |

In `robustness_results.csv` the column `training_mode` is empty and the training type is in `subgroup`.

The generalization, robustness, and representative-performance analyses use the individually tuned models. The other analyses use the matched models. `outputs/publication_assets/supplementary_data/` repeats the analysis tables cited by the paper.

The FP-only results are from the reruns at a lower learning rate in 32-bit precision. `outputs/final/matched_final_results.csv` keeps the ten original FP-only runs, which stopped early because of numerical instability. `outputs/analyses/fp_only_stability/` compares both sets.

Columns named `canonical_*` in the string-notation tables refer to the strings distributed with QMe14S, which are not always RDKit canonical SMILES.

## Figure sources

| Figure | File stem in `outputs/publication_assets/figures/` |
|---|---|
| 1–7 | `figure_01_*` to `figure_07_*` |
| S1 | `figure_s09_hyperparameter_search` |
| S2 | `figure_s05_optimized_family_context` |
| S3 | `figure_s08_seed_distributions` |
| S4 | `figure_s01_fingerprint_sensitivity` |
| S5 | `figure_s02_valid_string_enumeration` |
| S6 | `figure_s04_cross_attention_diagnostics` |
| S7 | `figure_s10_inversion_symmetry_audit` |
| S8 | `figure_s06_full_generalization_heatmap` |
| S9 | `figure_s07_full_corruption_grid` |
| S10 | `figure_s03_compute_cost` |
| S11 | `figure_s11_directional_representative_spectra` |
| S12 | `figure_s12_directional_error_distributions` |

## License and QMe14S content

This record is released under CC BY 4.0. The SMILES strings, formulas, and computed IR and Raman spectra in this record come from QMe14S (M. Yuan et al., DOI: 10.1021/acs.jpclett.5c00839; data at https://figshare.com/s/889262a4e999b5c9a5b3), distributed under a CC BY licence. Changes made here: 1,881 molecules were removed by quality filters, the spectra were averaged from 3,500 to 700 points and divided by their own maximum, and randomized SMILES and SELFIES were generated from the original strings.

## Separate files

The `.tar` files of the same record contain the split indices and the checkpoints of the 160 matched, 90 individually tuned, and 100 corruption-test models. The `split` column of `data/processed/qme14s_700/qme14s_overlap_summary.csv` assigns each retained molecule to the training, validation, or test set of the random split. The scaffold split and the 24 holdouts are in `data/manifests/splits/`. `canonical_split.json` holds only sizes and hashes.

Checkpoints of the 1,250 generalization runs and the 90 fingerprint-setting runs are not stored. They can be retrained from the configurations. Predicted spectra are not stored and can be regenerated from the stored checkpoints. The processed spectra are in `processed_spectra.tar`. `spectra-data prepare` also rebuilds them from `IR_broaden.zip`, `Raman_broaden.zip`, and `OPT_186102.h5` of QMe14S, placed in `data/raw/qme14s/`.

## Running the stored checkpoints

Unpack the `.tar` files in the repository root. The composition and fingerprint models also read feature files that are computed from the SMILES strings in `dataset.npz`. This command writes them in a few minutes:

```bash
python -c "from spectra_translator.data.campaign_data import materialize_structure_features as build; build('data/processed/qme14s_700')"
```

Each run folder holds `best.pt` and `resolved_config.yaml`. `spectra_translator.training.predict_split(config, checkpoint, "test")` returns the predicted, target, and source spectra of the test set.
