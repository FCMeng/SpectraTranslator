# SpectraTranslator

Code for the paper "How much does molecular information add to translation between infrared and Raman spectra?" by Fanchen Meng and Zhenzhen Zhang.

SpectraTranslator trains and analyzes transformer models that predict a computed Raman spectrum from a computed infrared (IR) spectrum, and the reverse. Controlled comparisons separate the contributions of the source spectrum, molecular composition, molecular connectivity, and model capacity.

## Installation

```bash
conda env create -f environment.yml
conda activate spectratrans
```

This also installs the package and its development tools. `requirements-lock.txt` lists the package versions recorded during training.

## Data

| Record | Contents |
|---|---|
| [10.5281/zenodo.25804520](https://doi.org/10.5281/zenodo.25804520) | Results, run configurations, figures, tables, split indices, processed spectra, and model checkpoints |
| [10.5281/zenodo.25804231](https://doi.org/10.5281/zenodo.25804231) | Version 1.0.0 of this code |

Each data archive unpacks in the repository root and creates the folders it needs under `outputs/`, `data/`, and `configs/`. `docs/data_archive.md` describes the files and maps the model names to those in the paper.

The raw QMe14S files are not redistributed. To process the spectra again, download them from the source and set their locations in `configs/data.yaml`.

## Rebuild the figures and tables

Unpack `spectratranslator-data.zip` in the repository root, then run:

```bash
spectra-assets build --config configs/analysis.yaml
```

This needs no GPU, spectra, or model checkpoints. The output is written to `outputs/publication_assets/`.

## Train and evaluate

Prepare the dataset:

```bash
spectra-data prepare --config configs/data.yaml
spectra-data audit --config configs/data.yaml
```

Each training stage uses the same four commands, shown here for the final matched models:

```bash
spectra-campaign generate --stage matched_final
spectra-campaign submit --stage matched_final
spectra-campaign check --stage matched_final
spectra-campaign collect --stage matched_final
```

`submit` sends the jobs to a Slurm cluster. The stages depend on one another, and `docs/cluster_runbook.md` gives their order, the expected number of jobs, and the analysis commands. `docs/analysis_contract.md` defines the comparisons and statistics.

The preflight and tuning configurations were generated with earlier defaults, so use the copies in the data archive (`configs/generated/`) rather than regenerating them. Later stages read `outputs/preflight/selected_protocol.json` and `outputs/preflight/selected_backbone.json`, and their configurations can be regenerated with this version.

## Tests

```bash
pytest -q
```

## License

The code is released under the MIT License (see `LICENSE`). The spectra and SMILES strings used in this work come from QMe14S (DOI: 10.1021/acs.jpclett.5c00839), distributed under a CC BY licence.
