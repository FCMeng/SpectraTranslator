from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator

from spectra_translator.provenance import FORBIDDEN_OUTPUT_TERMS, assert_publication_neutral_path
from spectra_translator.utils import ensure_dir


COLORS = {
    "none": "#7A7A7A",
    "composition": "#2A9D8F",
    "fingerprint": "#E9C46A",
    "smiles": "#D55E00",
    "selfies": "#0072B2",
    "positive": "#2A9D8F",
    "negative": "#C44E52",
    "ir_to_raman": "#D55E00",
    "raman_to_ir": "#0072B2",
}
DIRECTION_LABELS = {"ir_to_raman": "IR-to-Raman", "raman_to_ir": "Raman-to-IR"}
MODEL_LABELS = {
    "st": "ST",
    "capacity_st": "Capacity-ST",
    "null_cross_st": "NullCross-ST",
    "element_presence_st": "ElementPresence-ST",
    "element_count_st": "ElementCount-ST",
    "formula_count_st": "FormulaCount-ST",
    "formula_cross_st": "FormulaCross-ST",
    "fp_st": "FP-ST",
    "smiles_st": "SMILES-ST",
    "smiles_cross_st": "SMILESCross-ST",
    "selfies_st": "SELFIES-ST",
    "selfies_cross_st": "SELFIESCross-ST",
    "peak_mask_st": "PeakMask-ST",
    "peak_mask_smiles_cross_st": "PeakMask-SMILESCross-ST",
    "fp_only": "FP-only",
    "smiles_only": "SMILES-only",
    "source_only_tie": "ST (all tied)",
}
MODEL_COLORS = {
    "st": COLORS["none"],
    "capacity_st": "#999999",
    "null_cross_st": "#4D4D4D",
    "element_presence_st": "#80CDC1",
    "element_count_st": "#4DB6AC",
    "formula_count_st": "#2A9D8F",
    "formula_cross_st": "#16867A",
    "fp_st": "#D89B20",
    "fp_only": "#D89B20",
    "smiles_st": "#E76F51",
    "smiles_cross_st": COLORS["smiles"],
    "smiles_only": COLORS["smiles"],
    "selfies_st": "#56B4E9",
    "selfies_cross_st": COLORS["selfies"],
    "source_only_tie": "#B0B0B0",
}
ESTIMAND_LABELS = {
    "composition": "FormulaCross-ST vs\nNullCross-ST",
    "fingerprint_vs_formula_count": "FP-ST vs\nFormulaCount-ST",
    "smiles_connectivity": "SMILESCross-ST vs\nFormulaCross-ST",
    "selfies_connectivity": "SELFIESCross-ST vs\nFormulaCross-ST",
    "smiles_cross_attention": "SMILESCross-ST vs\nSMILES-ST",
    "selfies_cross_attention": "SELFIESCross-ST vs\nSELFIES-ST",
    "capacity": "Capacity-ST vs ST",
    "architecture_only": "NullCross-ST vs\nCapacity-ST",
    "fingerprint_source_spectrum": "FP-ST vs FP-only",
    "smiles_source_spectrum": "SMILESCross-ST vs SMILES-only",
    "smiles_vs_fingerprint": "SMILESCross vs FP-ST",
    "selfies_vs_fingerprint": "SELFIESCross vs FP-ST",
    "string_notation": "SELFIESCross vs SMILESCross",
}


def build_assets(config: dict[str, Any]) -> list[Path]:
    root = Path(config.get("output_root", "outputs"))
    figure_dir = ensure_dir(root / "publication_assets" / "figures")
    table_dir = ensure_dir(root / "publication_assets" / "tables")
    supplementary_dir = ensure_dir(root / "publication_assets" / "supplementary_data")
    for path in (figure_dir, table_dir, supplementary_dir):
        assert_publication_neutral_path(path)
    builders: list[tuple[str, Callable[[Path, Path], plt.Figure]]] = [
        ("figure_01_task_and_design", figure_task_design),
        ("figure_02_frequency_scaffold", figure_frequency_scaffold),
        ("figure_03_molecular_information_effects", figure_information_effects),
        ("figure_04_chemistry_and_direction", figure_chemistry),
        ("figure_05_same_formula_candidate_ranking", figure_candidate_ranking),
        ("figure_06_generalization", figure_generalization),
        ("figure_07_source_robustness", figure_robustness),
        ("figure_s01_fingerprint_sensitivity", figure_fingerprint_sensitivity),
        ("figure_s02_valid_string_enumeration", figure_valid_strings),
        ("figure_s03_compute_cost", figure_compute_cost),
        ("figure_s04_cross_attention_diagnostics", figure_attention),
        ("figure_s05_optimized_family_context", figure_optimized_context),
        ("figure_s06_full_generalization_heatmap", figure_full_generalization),
        ("figure_s07_full_corruption_grid", figure_full_corruption_grid),
        ("figure_s08_seed_distributions", figure_seed_distributions),
        ("figure_s09_hyperparameter_search", figure_hyperparameter_search),
        ("figure_s10_inversion_symmetry_audit", figure_inversion_symmetry),
    ]
    representative_root = root / "analyses" / "representative_performance"
    if (
        (representative_root / "representative_spectra.npz").exists()
        and (representative_root / "representative_selection.csv").exists()
    ):
        builders.append(
            ("figure_s11_directional_representative_spectra", figure_directional_representative_spectra)
        )
    if (representative_root / "per_molecule_error_distributions.csv.gz").exists():
        builders.append(
            ("figure_s12_directional_error_distributions", figure_directional_error_distributions)
        )
    outputs: list[Path] = []
    for name, builder in builders:
        figure = builder(root, supplementary_dir)
        outputs.extend(save_figure(figure, figure_dir / name))
        plt.close(figure)
    outputs.extend(build_compact_tables(root, table_dir, supplementary_dir))
    manifest = root / "publication_assets" / "asset_manifest.json"
    payload = {
        "figures": [str(path.relative_to(root)) for path in outputs if path.suffix in {".png", ".pdf"}],
        "tables": [str(path.relative_to(root)) for path in outputs if path.suffix == ".csv"],
        "scientific_order": [
            "task_and_design",
            "frequency_scaffold",
            "molecular_information_effects",
            "chemistry_and_direction",
            "same_formula_candidate_ranking",
            "generalization",
            "source_robustness",
        ],
    }
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    outputs.append(manifest)
    assert_neutral_output_tree(root)
    return outputs


# Figures are laid out 8.6 in wide, so text stays legible at the 17.1 cm double-column width.
PRINT_WIDTH = 8.6


def style_axis(axis: plt.Axes, *, grid: bool = False) -> None:
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("#222222")
    axis.tick_params(direction="out", length=3.5, width=0.8, labelsize=10)
    axis.xaxis.label.set_fontsize(11)
    axis.yaxis.label.set_fontsize(11)
    if grid:
        axis.grid(axis="x", color="#D9D9D9", linewidth=0.6, zorder=0)


def panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(-0.10, 1.04, label, transform=axis.transAxes, fontsize=14, fontweight="bold", va="bottom")


def model_label(value: str) -> str:
    return MODEL_LABELS.get(str(value), str(value).replace("_", " "))


def formula_label(value: str) -> str:
    return re.sub(r"(\d+)", r"$_{\1}$", str(value))


HOLDOUT_LABELS = {
    "bemis_murcko_scaffold": "Bemis-Murcko scaffold",
    "heteroatom_rich_ge_3": "At least 3 heteroatoms",
    "size_high_heavy_atoms_ge_9": "At least 9 heavy atoms",
    "size_low_heavy_atoms_le_7": "At most 7 heavy atoms",
}
# Parameters in the order defined by analysis/robustness.py.
CORRUPTION_LABELS = {
    "gaussian": ("Gaussian noise, SD {}", None),
    "baseline": ("Baseline drift, up to {}", (0.02, 0.05, 0.10, 0.20)),
    "shift": ("Shift, up to {} cm$^{{-1}}$", (5, 10, 20, 40)),
    "resolution": ("Resolution, {} cm$^{{-1}}$", (10, 25, 50, 100)),
    "spikes": ("Spikes, {}", (1, 3, 5, 10)),
    "missing_window": ("Missing window, {} cm$^{{-1}}$", (50, 100, 250, 500)),
}


def corruption_label(value: str) -> str:
    family, _, level = str(value).rpartition("_")
    if family not in CORRUPTION_LABELS:
        return str(value).replace("_", " ")
    template, levels = CORRUPTION_LABELS[family]
    return template.format(level if levels is None else levels[int(level) - 1])


def holdout_label(value: str) -> str:
    if str(value).replace("_holdout", "") in HOLDOUT_LABELS:
        return HOLDOUT_LABELS[str(value).replace("_holdout", "")]
    words = str(value).replace("_holdout", "").split("_")
    if words[0] == "element" and len(words) == 2:
        return f"Element {words[1].capitalize()}"
    text = " ".join(words)
    return text[:1].upper() + text[1:]


def add_direction_legend(axis: plt.Axes, *, location: str = "best") -> None:
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLORS[direction],
            markeredgecolor=COLORS[direction],
            markersize=5,
            label=label,
        )
        for direction, label in DIRECTION_LABELS.items()
    ]
    axis.legend(handles=handles, frameon=False, fontsize=9, loc=location)


def interval_plot(
    axis: plt.Axes,
    table: pd.DataFrame,
    *,
    label_column: str,
    value_column: str,
    low_column: str,
    high_column: str,
    color_by_direction: bool = True,
    fontsize: float = 8.5,
    paired: bool = False,
) -> None:
    """Draw point-and-interval rows; `paired` puts the two directions of one label close together."""
    data = table.reset_index(drop=True)
    rows = np.arange(len(data))
    y = rows // 2 * 2 + rows % 2 * 0.75 if paired else rows
    for index, row in data.iterrows():
        color = (
            COLORS.get(str(row.get("direction")), "#4C78A8")
            if color_by_direction
            else (COLORS["positive"] if row[value_column] >= 0 else COLORS["negative"])
        )
        axis.errorbar(
            float(row[value_column]),
            y[index],
            xerr=[
                [float(row[value_column] - row[low_column])],
                [float(row[high_column] - row[value_column])],
            ],
            fmt="o",
            color=color,
            ecolor=color,
            capsize=3.5,
            capthick=1.0,
            markersize=4.5,
            linewidth=1.1,
            zorder=3,
        )
    axis.axvline(0, color="#222222", linewidth=0.8, zorder=1)
    if paired:
        axis.set_yticks(y[::2] + 0.375, data[label_column].iloc[::2], fontsize=fontsize)
    else:
        axis.set_yticks(y, data[label_column], fontsize=fontsize)
    axis.invert_yaxis()
    style_axis(axis, grid=True)


def draw_structure_in_gap(axis: plt.Axes, smiles: str, formula: str) -> None:
    """Place the structure over the empty 1,900-2,700 cm-1 region so that no peak is covered."""
    import io

    from PIL import Image
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    drawer = rdMolDraw2D.MolDraw2DCairo(440, 380)
    drawer.drawOptions().clearBackground = False
    drawer.drawOptions().bondLineWidth = 4
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, Chem.MolFromSmiles(smiles))
    drawer.FinishDrawing()
    image = np.asarray(Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA"))
    axis.imshow(image, extent=(0.40, 0.65, 0.68, 0.94), aspect="auto", zorder=1)
    axis.text(0.525, 0.665, formula_label(formula), fontsize=9.5, ha="center", va="top")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)


def figure_task_design(root: Path, _: Path) -> plt.Figure:
    figure = plt.figure(figsize=(PRINT_WIDTH, 5.6))
    grid = figure.add_gridspec(2, 2, width_ratios=(1.25, 1.0), height_ratios=(1.35, 1.0))
    axes = (figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1]), figure.add_subplot(grid[1, :]))
    titles = ("Paired computed spectra", "Input pathways", "Factors varied among the matched models")
    for label, axis, title in zip("ABC", axes, titles):
        style_axis(axis)
        panel_label(axis, label)
        axis.set_title(title, fontsize=11, pad=8)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
    representative = root / "analyses/representative_performance/representative_spectra.npz"
    if representative.exists():
        data = np.load(representative, allow_pickle=True)
        frequency = data["ir_to_raman_frequency"]
        ir = data["ir_to_raman_source"]
        raman = data["ir_to_raman_target"]
        # Older exports hold spectra without the molecular identity; draw them without the structure.
        smiles = str(data["ir_to_raman_smiles"]) if "ir_to_raman_smiles" in data else ""
        formula = str(data["ir_to_raman_formula"]) if "ir_to_raman_formula" in data else ""
        axes[0].plot(
            (frequency - frequency.min()) / (frequency.max() - frequency.min()),
            0.57 + 0.27 * ir,
            color=COLORS["ir_to_raman"],
            linewidth=1.1,
        )
        axes[0].plot(
            (frequency - frequency.min()) / (frequency.max() - frequency.min()),
            0.12 + 0.27 * raman,
            color=COLORS["raman_to_ir"],
            linewidth=1.1,
        )
        if smiles:
            draw_structure_in_gap(axes[0], smiles, formula)
    else:
        x = np.linspace(0.08, 0.92, 280)
        ir = np.exp(-((x - 0.32) / 0.035) ** 2) + 0.55 * np.exp(-((x - 0.70) / 0.025) ** 2)
        raman = 0.30 * np.exp(-((x - 0.32) / 0.035) ** 2) + np.exp(-((x - 0.70) / 0.025) ** 2)
        axes[0].plot(x, 0.57 + 0.27 * ir, color=COLORS["ir_to_raman"], linewidth=1.1)
        axes[0].plot(x, 0.12 + 0.27 * raman, color=COLORS["raman_to_ir"], linewidth=1.1)
    axes[0].text(0.06, 0.88, r"IR: $\partial\mu/\partial Q$", color=COLORS["ir_to_raman"], fontsize=10.5, va="top")
    axes[0].text(0.06, 0.43, r"Raman: $\partial\alpha/\partial Q$", color=COLORS["raman_to_ir"], fontsize=10.5, va="top")
    axes[0].text(0.50, 0.025, "Same harmonic-mode frequencies", ha="center", fontsize=9.5)
    # The spectra are drawn over the unit interval, which spans 500-4,000 cm-1.
    ticks = np.arange(1000, 4001, 1000)
    axes[0].set_xticks((ticks - 500) / 3500, ticks)
    axes[0].set_xlabel("Wavenumber (cm$^{-1}$)")
    axes[0].set_ylabel("Relative intensity")

    pathway_rows = (
        (0.76, "Source only", "source spectrum", COLORS["none"]),
        (0.50, "Structure only", "fingerprint or SMILES", COLORS["fingerprint"]),
        (0.24, "Source + molecule", "spectrum + composition or structure", COLORS["smiles"]),
    )
    for y, heading, detail, color in pathway_rows:
        axes[1].add_patch(
            Rectangle((0.10, y - 0.09), 0.80, 0.17, facecolor=color, alpha=0.16, edgecolor="#333333")
        )
        axes[1].text(0.50, y + 0.025, heading, ha="center", va="center", fontsize=10, fontweight="bold")
        axes[1].text(0.50, y - 0.035, detail, ha="center", va="center", fontsize=8.5)

    columns = (
        ("Information", ("none", "composition", "connectivity"), COLORS["composition"]),
        ("Representation", ("counts", "fingerprint", "SMILES / SELFIES"), COLORS["fingerprint"]),
        ("Fusion", ("one pooled token", "cross-attention to\nindividual tokens"), COLORS["smiles"]),
        ("Model size", ("shared backbone", "enlarged\n(source only)"), COLORS["none"]),
    )
    for x0, (heading, values, color) in zip((0.02, 0.265, 0.51, 0.755), columns):
        axes[2].add_patch(Rectangle((x0, 0.17), 0.225, 0.76, facecolor=color, alpha=0.12, edgecolor="#333333"))
        axes[2].text(x0 + 0.1125, 0.80, heading, ha="center", fontweight="bold", fontsize=9.5)
        for row, value in enumerate(values):
            axes[2].text(
                x0 + 0.1125,
                0.65 - row * 0.17,
                value,
                ha="center",
                va="center",
                fontsize=8.5,
                linespacing=1.1,
            )
    axes[2].text(
        0.50,
        0.06,
        "Same tuning budget for every model",
        ha="center",
        fontsize=9,
        fontweight="bold",
    )
    figure.tight_layout(w_pad=2.0)
    return figure


def figure_frequency_scaffold(root: Path, _: Path) -> plt.Figure:
    baseline = require_csv(root / "analyses/frequency_scaffold/frequency_scaffold_baselines.csv")
    pathway = require_csv(root / "publication_assets/supplementary_data/source_structure_pathway_decomposition.csv")
    figure, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH, 5.0), sharey=True)
    selected = pathway[
        pathway.model.isin([
                "fp_only", "peak_mask_st", "smiles_only",
                "st", "formula_cross_st", "fp_st", "smiles_cross_st",
            ])
        & (pathway.evaluation == "normal_test_input")
    ].copy()
    source_zero = pathway[
        (pathway.model == "smiles_cross_st") & (pathway.evaluation == "source_zero_inference")
    ].copy()
    source_zero["model"] = "smiles_cross_st_source_zero"
    selected = pd.concat([selected, source_zero], ignore_index=True)
    # The decomposition table omits the model that combines peak positions with SMILES tokens.
    final_path = root / "final/matched_final_results.csv"
    if final_path.exists():
        final = pd.read_csv(final_path, usecols=["model", "direction", "rmse"], low_memory=False)
        combined = final[final.model == "peak_mask_smiles_cross_st"]
        combined = combined.groupby(["model", "direction"], as_index=False).rmse.mean()
        selected = pd.concat([selected, combined.rename(columns={"rmse": "rmse_mean"})], ignore_index=True)
    for label, direction, axis in zip("AB", DIRECTION_LABELS, axes):
        base_group = baseline[
            (baseline.direction == direction)
            & baseline.baseline.isin(
                [
                    "copy_source",
                    "unit_peak_positions",
                    "frequency_conditioned_peak_intensity",
                    "train_mean_target",
                ]
            )
        ][["baseline", "rmse"]].rename(columns={"baseline": "model", "rmse": "rmse_mean"})
        group = pd.concat(
            [base_group, selected[selected.direction == direction][["model", "rmse_mean"]]],
            ignore_index=True,
        )
        row_groups = (
            (
                "no trained model",
                (
                    "unit_peak_positions",
                    "copy_source",
                    "frequency_conditioned_peak_intensity",
                    "train_mean_target",
                ),
            ),
            ("zeroed at test time", ("smiles_cross_st_source_zero",)),
            ("trained on partial input", ("fp_only", "peak_mask_st", "smiles_only", "peak_mask_smiles_cross_st")),
            ("full source spectrum", ("st",)),
            ("full source + molecule", ("formula_cross_st", "fp_st", "smiles_cross_st")),
        )
        desired = [name for _, names in row_groups for name in names]
        group["_order"] = group.model.map({name: index for index, name in enumerate(desired)})
        group = group.sort_values("_order")
        # Gray levels mark the input available, because orange and blue mean direction in the other figures.
        shades = dict(zip((name for name, _ in row_groups), ("#D0D0D0", "#D0D0D0", "#9A9A9A", "#4A4A4A", "#4A4A4A")))
        colors = [
            next(shades[group_label] for group_label, names in row_groups if name in names) for name in group.model
        ]
        labels = {
            "unit_peak_positions": "Unit-height source peaks",
            "copy_source": "Copy source",
            "frequency_conditioned_peak_intensity": "Average-intensity source peaks",
            "train_mean_target": "Training-set mean target",
            "smiles_cross_st_source_zero": "SMILESCross-ST (source zeroed)",
        }
        axis.barh(
            [labels.get(name, model_label(name)) for name in group.model],
            group.rmse_mean,
            color=colors,
            zorder=2,
            height=0.70,
        )
        if label == "A":
            axis.invert_yaxis()
        axis.set_xlabel("Global RMSE")
        axis.set_xlim(0, 0.27)
        axis.set_xticks(np.arange(0, 0.161, 0.04))
        axis.set_title(DIRECTION_LABELS[direction], fontsize=12)
        style_axis(axis, grid=True)
        panel_label(axis, label)
        # Separators follow the rows actually drawn, so a missing or added model cannot shift a label.
        drawn = list(group.model)
        first_row = 0
        for group_label, names in row_groups:
            count = sum(name in drawn for name in names)
            if not count:
                continue
            if first_row:
                axis.axhline(first_row - 0.5, color="#BFBFBF", linewidth=0.8)
            axis.text(
                0.985,
                first_row + (count - 1) / 2,
                group_label,
                transform=axis.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8.5,
                color="#555555",
            )
            first_row += count
    figure.tight_layout(w_pad=2.0)
    return figure


def figure_information_effects(root: Path, _: Path) -> plt.Figure:
    hierarchical_path = root / "analyses/information_effects/hierarchical_rmse_effects.csv"
    table = (
        require_csv(hierarchical_path)
        if hierarchical_path.exists()
        else require_csv(root / "analyses/information_effects/paired_effects.csv")
    )
    additional_path = root / "analyses/information_effects/additional_rmse_effects.csv"
    if additional_path.exists():
        table = pd.concat([table, pd.read_csv(additional_path)], ignore_index=True)
    table = table[table.metric == "rmse"]
    figure = plt.figure(figsize=(PRINT_WIDTH, 7.0))
    grid = figure.add_gridspec(2, 2, height_ratios=(1.0, 0.50), wspace=0.62, hspace=0.36)
    axes = (figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1]), figure.add_subplot(grid[1, :]))
    panels = (
        (
            "A",
            ["composition", "fingerprint_vs_formula_count", "smiles_connectivity", "selfies_connectivity"],
            "Composition and connectivity",
        ),
        (
            "B",
            ["capacity", "architecture_only", "smiles_cross_attention", "selfies_cross_attention"],
            "Capacity, architecture, and fusion",
        ),
        (
            "C",
            ["fingerprint_source_spectrum", "smiles_source_spectrum"],
            "Contribution of the source spectrum",
        ),
    )
    for axis, (label, estimands, title) in zip(axes, panels):
        group = table[table.estimand.isin(estimands)].copy()
        group["_estimand_order"] = group.estimand.map({name: index for index, name in enumerate(estimands)})
        group["_direction_order"] = group.direction.map({name: index for index, name in enumerate(DIRECTION_LABELS)})
        group = group.sort_values(["_estimand_order", "_direction_order"]).reset_index(drop=True)
        group["display"] = [
            ESTIMAND_LABELS.get(estimand, estimand.replace("_", " "))
            if index % len(DIRECTION_LABELS) == 0
            else ""
            for index, estimand in enumerate(group.estimand)
        ]
        interval_plot(
            axis,
            group,
            label_column="display",
            value_column="mean_effect",
            low_column="ci95_low",
            high_column="ci95_high",
            fontsize=9.5,
            paired=True,
        )
        axis.set_xlabel("RMSE improvement", fontsize=10.5)
        axis.set_title(title, fontsize=11)
        axis.xaxis.set_major_locator(MaxNLocator(8 if label == "C" else 4))
        panel_label(axis, label)
        if label == "A":
            add_direction_legend(axis, location="lower left")
        if label == "C":
            axis.set_title("Contribution of the source spectrum (axis range differs from A and B)", fontsize=11)
    figure.subplots_adjust(left=0.18, right=0.98, bottom=0.08, top=0.95)
    return figure


def _chemical_headroom_by_seed(root: Path, model: str) -> pd.DataFrame:
    metrics_path = root / "analyses/information_effects/per_sample_metrics.csv.gz"
    detail_path = root / "analyses/chemical_resolution/per_molecule_chemical_effects.csv.gz"
    if not metrics_path.exists() or not detail_path.exists():
        return pd.DataFrame()
    descriptors = ["heteroatoms", "target_only_peak_fraction", "target_spectral_entropy"]
    slices = ["has_aromatic_atom", "has_nitrile", "is_halogenated", "has_ring", "has_carbonyl", "has_amine"]
    annotation_columns = ["sample_row", "direction", *descriptors, *slices]
    annotations = pd.read_csv(detail_path, usecols=annotation_columns).drop_duplicates(["sample_row", "direction"])
    metric_parts = []
    for chunk in pd.read_csv(
        metrics_path,
        usecols=["model", "direction", "seed", "sample_row", "rmse"],
        chunksize=400_000,
    ):
        selected = chunk[chunk.model.isin(["st", model])]
        if not selected.empty:
            metric_parts.append(selected)
    metrics = pd.concat(metric_parts, ignore_index=True).merge(
        annotations, on=["sample_row", "direction"], how="inner", validate="many_to_one"
    )
    rows: list[dict[str, Any]] = []
    for direction in DIRECTION_LABELS:
        direction_annotations = annotations[annotations.direction == direction]
        direction_metrics = metrics[metrics.direction == direction].copy()
        for descriptor in slices:
            sample_rows = set(direction_annotations.loc[direction_annotations[descriptor].astype(bool), "sample_row"])
            block = direction_metrics[direction_metrics.sample_row.isin(sample_rows)]
            means = block.groupby(["seed", "model"], as_index=False).rmse.mean().pivot(index="seed", columns="model", values="rmse")
            for seed, values in means.iterrows():
                rows.append({
                    "kind": "slice", "descriptor": descriptor, "level": "present", "direction": direction,
                    "seed": int(seed), "n_molecules": len(sample_rows), "st_rmse": values["st"],
                    "conditioned_rmse": values[model], "improvement": values["st"] - values[model],
                })
        for descriptor in descriptors:
            # Same bins as continuous_slice_headroom.csv: molecules with equal values stay together.
            bins = pd.qcut(direction_annotations[descriptor], 4, labels=False, duplicates="drop")
            mapping = direction_annotations[["sample_row", descriptor]].copy()
            mapping["quantile_bin"] = bins.to_numpy()
            mapped = direction_metrics.drop(columns=[descriptor]).merge(mapping, on="sample_row", how="inner")
            for quantile_bin, quantile_block in mapped.groupby("quantile_bin"):
                means = quantile_block.groupby(["seed", "model"], as_index=False).rmse.mean().pivot(index="seed", columns="model", values="rmse")
                descriptor_mean = float(mapping.loc[mapping.quantile_bin == quantile_bin, descriptor].mean())
                n_molecules = int((mapping.quantile_bin == quantile_bin).sum())
                for seed, values in means.iterrows():
                    rows.append({
                        "kind": "continuous", "descriptor": descriptor, "level": int(quantile_bin),
                        "direction": direction, "seed": int(seed), "n_molecules": n_molecules,
                        "descriptor_mean": descriptor_mean, "st_rmse": values["st"],
                        "conditioned_rmse": values[model], "improvement": values["st"] - values[model],
                    })
    return pd.DataFrame(rows)


def _t_quantile_975(degrees: int) -> float:
    """97.5% quantile of Student's t, from t = sqrt(df) tan(a), whose density in a is cos(a)**(df - 1)."""
    angle = np.linspace(0.0, np.pi / 2, 200_001)
    density = np.cos(angle) ** (degrees - 1)
    cumulative = np.concatenate([[0.0], np.cumsum((density[1:] + density[:-1]) / 2)])
    return float(np.sqrt(degrees) * np.tan(np.interp(0.95, cumulative / cumulative[-1], angle)))


def _mean_t_interval(values: pd.Series) -> tuple[float, float, float]:
    values = values.dropna().to_numpy(dtype=float)
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, mean, mean
    half_width = _t_quantile_975(len(values) - 1) * float(np.std(values, ddof=1)) / np.sqrt(len(values))
    return mean, mean - half_width, mean + half_width


def figure_chemistry(root: Path, _: Path) -> plt.Figure:
    table = require_csv(root / "analyses/chemical_resolution/chemical_slice_effects.csv")
    selected_model = "selfies_cross_st" if "selfies_cross_st" in set(table.model) else "smiles_cross_st"
    seed_table = _chemical_headroom_by_seed(root, selected_model)
    figure, axes = plt.subplots(2, 2, figsize=(PRINT_WIDTH, 7.4))
    slice_labels = {
        "has_aromatic_atom": "Aromatic", "has_nitrile": "Nitrile", "is_halogenated": "Halogenated",
        "has_ring": "Ring-containing", "has_carbonyl": "Carbonyl", "has_amine": "Amine",
    }
    slices = list(slice_labels)
    axis = axes[0, 0]
    if not seed_table.empty:
        block = seed_table[(seed_table.kind == "slice") & seed_table.descriptor.isin(slices)]
        y = np.arange(len(slices))
        for direction, offset, marker in zip(DIRECTION_LABELS, (-0.12, 0.12), ("o", "D")):
            centers, lows, highs, counts = [], [], [], []
            for descriptor in slices:
                subset = block[(block.direction == direction) & (block.descriptor == descriptor)]
                center, low, high = _mean_t_interval(subset.improvement)
                centers.append(center); lows.append(low); highs.append(high)
                counts.append(int(subset.n_molecules.iloc[0]))
            axis.errorbar(
                centers, y + offset, xerr=np.vstack([np.asarray(centers)-lows, np.asarray(highs)-centers]),
                fmt=marker, markersize=5.5, capsize=4, linewidth=1.1,
                color=COLORS[direction], label=DIRECTION_LABELS[direction],
            )
        counts = [int(block[block.descriptor == descriptor].n_molecules.iloc[0]) for descriptor in slices]
        axis.set_yticks(y, [f"{slice_labels[name]}\n(n={count:,})" for name, count in zip(slices, counts)])
        axis.invert_yaxis()
        axis.axvline(0, color="#222222", linewidth=0.8)
        axis.set_xlabel("RMSE improvement over ST")
        axis.legend(frameon=False, fontsize=9, loc="upper left")
        axis.set_xlim(left=0)
        axis.set_ylim(len(slices) - 0.4, -1.05)
    else:
        fallback = table[(table.model == selected_model) & table.slice.isin(slices) & table.value.astype(str).str.lower().isin(["true", "1"])]
        for direction, offset in zip(DIRECTION_LABELS, (-0.12, 0.12)):
            part = fallback[fallback.direction == direction].set_index("slice").reindex(slices)
            axis.scatter(part.mean_rmse_gain_vs_st, np.arange(len(slices)) + offset, color=COLORS[direction], label=DIRECTION_LABELS[direction])
        axis.set_yticks(np.arange(len(slices)), [slice_labels[name] for name in slices]); axis.invert_yaxis()
    axis.set_title("Improvement by chemical group", fontsize=11)
    style_axis(axis, grid=True); panel_label(axis, "A")

    descriptors = [
        ("B", "heteroatoms", "Heteroatom count", axes[0, 1]),
        ("C", "target_only_peak_fraction", "Target-only peak fraction", axes[1, 0]),
        ("D", "target_spectral_entropy", "Target spectral entropy", axes[1, 1]),
    ]
    for label, descriptor, title, axis in descriptors:
        block = seed_table[(seed_table.kind == "continuous") & (seed_table.descriptor == descriptor)]
        bin_counts: dict[str, list[tuple[float, int]]] = {}
        for direction, linestyle in zip(DIRECTION_LABELS, ("-", "--")):
            direction_block = block[block.direction == direction]
            for metric, color, marker, prefix in (
                ("st_rmse", "#777777", "s", "ST"),
                ("conditioned_rmse", COLORS[direction], "o", model_label(selected_model)),
            ):
                centers, lows, highs, x_values, counts = [], [], [], [], []
                for quantile_bin in sorted(direction_block.level.unique()):
                    subset = direction_block[direction_block.level == quantile_bin]
                    center, low, high = _mean_t_interval(subset[metric])
                    centers.append(center); lows.append(low); highs.append(high)
                    x_values.append(float(subset.descriptor_mean.iloc[0])); counts.append(int(subset.n_molecules.iloc[0]))
                axis.errorbar(
                    x_values, centers, yerr=np.vstack([np.asarray(centers)-lows, np.asarray(highs)-centers]),
                    color=color, linestyle=linestyle, marker=marker, markersize=4.5, capsize=3,
                    linewidth=1.15, label=f"{prefix}, {DIRECTION_LABELS[direction]}",
                )
            bin_counts[direction] = list(zip(x_values, counts))
        axis.set_xlabel(title)
        axis.set_ylabel("Mean molecule-level RMSE")
        axis.set_title(f"Error versus {title.lower()}", fontsize=11)
        style_axis(axis, grid=True); panel_label(axis, label)
        low, high = axis.get_ylim()
        axis.set_ylim(low - 0.12 * (high - low), high)
        if bin_counts and descriptor == "heteroatoms":
            axis.margins(x=0.16)
            for x_value, count in bin_counts["ir_to_raman"]:
                axis.text(
                    x_value, 0.02, f"n={count:,}", transform=axis.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color="#555555",
                )
    handles, labels = axes[0, 1].get_legend_handles_labels()
    if handles:
        figure.legend(
            handles, labels, frameon=False, fontsize=9.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0),
            title="Panels B-D", title_fontsize=9.5,
        )
    figure.tight_layout(rect=(0, 0.10, 1, 1), w_pad=1.6, h_pad=1.8)
    return figure


def figure_candidate_ranking(root: Path, _: Path) -> plt.Figure:
    table = require_csv(root / "analyses/candidate_ranking/candidate_ranking_summary.csv")
    interval_path = root / "analyses/candidate_ranking/candidate_group_bootstrap_intervals.csv"
    intervals = pd.read_csv(interval_path) if interval_path.exists() else pd.DataFrame()
    example_paths = sorted((root / "analyses/candidate_ranking").glob("candidate_example_*.npz"))
    if not example_paths:
        raise FileNotFoundError("Candidate-ranking spectral example was not generated.")
    example = np.load(example_paths[0], allow_pickle=True)
    figure = plt.figure(figsize=(PRINT_WIDTH, 7.6))
    grid_spec = figure.add_gridspec(
        2,
        2,
        width_ratios=(0.85, 1.35),
        height_ratios=(1.0, 0.95),
        wspace=0.28,
        hspace=0.32,
    )
    axes = (
        figure.add_subplot(grid_spec[0, 0]),
        figure.add_subplot(grid_spec[0, 1]),
        figure.add_subplot(grid_spec[1, 1]),
        figure.add_subplot(grid_spec[1, 0]),
    )
    order = [
        "source_only_tie",
        "formula_cross_st",
        "fp_only",
        "smiles_only",
        "fp_st",
        "smiles_cross_st",
        "selfies_cross_st",
    ]
    available = [name for name in order if name in set(table.model)]
    y = np.arange(len(available))
    for direction, offset in zip(DIRECTION_LABELS, (-0.12, 0.12)):
        block = table[table.direction == direction].set_index("model").reindex(available)
        if not intervals.empty:
            interval_block = (
                intervals[
                    (intervals.direction == direction)
                    & (intervals.metric == "fractional_top1")
                ]
                .set_index("model")
                .reindex(available)
            )
            center = block.top1_accuracy.to_numpy(dtype=float)
            low = interval_block.ci95_low.to_numpy(dtype=float)
            high = interval_block.ci95_high.to_numpy(dtype=float)
            axes[0].errorbar(
                center,
                y + offset,
                xerr=np.vstack([center - low, high - center]),
                fmt="o",
                markersize=5,
                capsize=3,
                linewidth=1.1,
                color=COLORS[direction],
                label=DIRECTION_LABELS[direction],
                zorder=3,
            )
        else:
            axes[0].scatter(
                block.top1_accuracy,
                y + offset,
                s=28,
                color=COLORS[direction],
                label=DIRECTION_LABELS[direction],
                zorder=3,
            )
    axes[0].set_yticks(y, [model_label(name) for name in available], fontsize=9.5)
    axes[0].set_xlabel("Expected top-1 accuracy")
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(len(available) - 0.5, -1.15)
    axes[0].set_title("Same-formula ranking", fontsize=11)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2, columnspacing=0.8, handletextpad=0.2)
    style_axis(axes[0], grid=True)
    panel_label(axes[0], "A")
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw

        candidate_order = np.argsort(example["scores"])[:4]
        molecules = [Chem.MolFromSmiles(str(example["candidate_smiles"][index])) for index in candidate_order]
        true_candidate = int(np.asarray(example["true_candidate"]).item())
        legends = [
            f"{'true; ' if index == true_candidate else ''}rank {rank + 1}; RMSE {example['scores'][index]:.3f}"
            for rank, index in enumerate(candidate_order)
        ]
        draw_options = Draw.MolDrawOptions()
        draw_options.legendFontSize = 24
        draw_options.legendFraction = 0.18
        grid = Draw.MolsToGridImage(
            molecules,
            molsPerRow=2,
            subImgSize=(400, 270),
            legends=legends,
            drawOptions=draw_options,
        )
        axes[1].imshow(np.asarray(grid))
    except ImportError as exc:
        raise ImportError("RDKit is required to render the candidate structures.") from exc
    axes[1].axis("off")
    axes[1].set_title(
        f"{formula_label(str(example['formula']))}: four best-ranked of {len(example['scores'])} candidates",
        fontsize=11,
    )
    panel_label(axes[1], "B")
    # Traces are offset so that each prediction can be compared with the target drawn behind it.
    traces = [("Computed IR source", example["source"], "#777777"), ("Computed Raman target", example["target"], "#111111")]
    comparison_colors = {"st": "#777777", "fp_st": MODEL_COLORS["fp_st"], "smiles_cross_st": MODEL_COLORS["smiles_cross_st"]}
    for model, prediction in zip(example["comparison_models"].astype(str), example["comparison_predictions"]):
        error = float(np.sqrt(np.mean((prediction - example["target"]) ** 2)))
        traces.append((f"{model_label(model)}, RMSE {error:.3f}", prediction, comparison_colors[model]))
    for index, (name, values, color) in enumerate(traces):
        offset = 1.15 * (len(traces) - 1 - index)
        if index > 1:
            axes[2].fill_between(
                example["frequency"], offset, offset + example["target"], color="#C4C4C4", linewidth=0
            )
        axes[2].plot(example["frequency"], offset + values, color=color, linewidth=1.0)
        axes[2].text(2230, offset + 0.62, name, color=color, fontsize=8.5, va="center")
    axes[2].set_xlabel("Wavenumber (cm$^{-1}$)")
    axes[2].set_ylabel("Normalized intensity (offset)")
    axes[2].set_yticks([])
    axes[2].set_ylim(-0.08, 1.15 * len(traces) + 0.05)
    axes[2].set_title("IR-to-Raman predictions, true candidate", fontsize=11)
    style_axis(axes[2])
    panel_label(axes[2], "D")

    rank_path = root / "analyses/candidate_ranking/candidate_ranks.csv.gz"
    rank_table = pd.read_csv(
        rank_path,
        usecols=["model", "direction", "seed", "formula", "n_candidates", "rank"],
    )
    rank_table = rank_table[
        (rank_table.model == "smiles_cross_st")
        & (rank_table.direction == "ir_to_raman")
        & (rank_table.seed == 42)
    ].copy()
    rank_table["tie_rank"] = (rank_table.n_candidates + 1.0) / 2.0
    rank_table["rank_separation"] = rank_table.tie_rank - rank_table["rank"]
    group_distribution = rank_table.groupby("formula", as_index=False).rank_separation.mean()
    selected_formula = str(example["formula"])
    selected_value = float(
        group_distribution.loc[group_distribution.formula == selected_formula, "rank_separation"].iloc[0]
    )
    axes[3].hist(group_distribution.rank_separation, bins=35, color="#D7D7D7", edgecolor="#555555", linewidth=0.5)
    axes[3].axvline(selected_value, color=COLORS["smiles"], linewidth=1.8)
    axes[3].annotate(
        f"group in B and D\n({formula_label(selected_formula)})",
        xy=(selected_value, axes[3].get_ylim()[1] * 0.82),
        xytext=(-8, 0), textcoords="offset points", ha="right", color=COLORS["smiles"], fontsize=9,
    )
    axes[3].set_xlabel("Mean rank improvement")
    axes[3].set_ylabel("Same-formula groups")
    axes[3].set_title("SMILESCross-ST, IR-to-Raman", fontsize=11)
    style_axis(axes[3], grid=True)
    panel_label(axes[3], "C")
    figure.subplots_adjust(left=0.17, right=0.98, bottom=0.08, top=0.95)
    return figure


def signed_label(value: float) -> str:
    rounded = round(value, 1)
    return "0.0" if rounded == 0 else f"{rounded:+.1f}".replace("-", "\u2212")


def figure_generalization(root: Path, _: Path) -> plt.Figure:
    table = require_csv(root / "analyses/generalization/paired_rmse_effects.csv")
    scaffold = require_csv(
        root / "analyses/generalization/scaffold_cluster_bootstrap_effects.csv"
    )
    targeted = table[table.split != "bemis_murcko_scaffold"]
    summary = require_csv(root / "analyses/generalization/targeted_holdout_summary.csv")
    figure = plt.figure(figsize=(PRINT_WIDTH, 7.4))
    grid = figure.add_gridspec(2, 2, height_ratios=(1.0, 1.0))
    axes = (figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1]), figure.add_subplot(grid[1, :]))
    scaffold = scaffold.sort_values(["model", "direction"]).reset_index(drop=True)
    scaffold["display"] = scaffold.model.map(model_label)
    interval_plot(
        axes[0],
        scaffold,
        label_column="display",
        value_column="mean_effect",
        low_column="ci95_low",
        high_column="ci95_high",
        color_by_direction=True,
        fontsize=9.5,
        paired=True,
    )
    axes[0].set_ylim(axes[0].get_ylim()[0], -1.9)
    add_direction_legend(axes[0], location="upper left")
    axes[0].set_xlabel("RMSE improvement over ST")
    axes[0].set_title("Unseen ring scaffolds", fontsize=11)
    panel_label(axes[0], "A")

    summary = summary.copy()
    if "minimum_effect" not in summary.columns:
        summary["minimum_effect"] = summary["split_bootstrap_ci95_low"]
        summary["maximum_effect"] = summary["split_bootstrap_ci95_high"]
    if "median_effect" not in summary.columns:
        summary["median_effect"] = summary["unweighted_mean_effect"]
    summary["display"] = summary.model.map(model_label)
    summary = summary.sort_values(["model", "direction"]).reset_index(drop=True)
    rows = np.arange(len(summary))
    y = rows // 2 * 2 + rows % 2 * 0.75
    axes[1].hlines(
        y,
        summary.minimum_effect,
        summary.maximum_effect,
        color="#777777",
        linewidth=1.2,
        zorder=1,
    )
    axes[1].scatter(
        summary.median_effect,
        y,
        marker="o",
        color="#222222",
        s=20,
        zorder=3,
        label="Median",
    )
    for direction, marker in (("ir_to_raman", "s"), ("raman_to_ir", "^")):
        mask = summary.direction == direction
        axes[1].scatter(
            summary.loc[mask, "unweighted_mean_effect"],
            y[mask],
            marker=marker,
            color=COLORS[direction],
            s=26,
            zorder=3,
            label=f"Mean, {DIRECTION_LABELS[direction]}",
        )
    axes[1].axvline(0, color="#222222", linewidth=0.8)
    axes[1].set_yticks(y[::2] + 0.375, summary.display.iloc[::2], fontsize=9.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("RMSE improvement over ST")
    axes[1].set_title("24 targeted holdouts", fontsize=11)
    axes[1].set_ylim(len(summary) - 0.6, -2.6)
    axes[1].set_xlim(right=0.0185)
    axes[1].text(0.0143, -0.75, "better\nthan ST", ha="center", va="center", fontsize=8)
    for row_y, count, total in zip(y, summary.positive_holdout_count, summary.n_targeted_holdouts):
        axes[1].text(0.0143, row_y, f"{int(count)}/{int(total)}", ha="center", va="center", fontsize=8.5)
    axes[1].legend(
        frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=8.5, loc="upper left"
    )
    style_axis(axes[1], grid=True)
    panel_label(axes[1], "B")
    split_range = targeted.groupby("split").mean_effect.agg(
        lambda values: float(values.max() - values.min())
    ).sort_values(ascending=False)
    selected_splits = split_range.head(min(5, len(split_range))).index
    heat = targeted[targeted.split.isin(selected_splits)].copy()
    heat["split_label"] = heat.split.map(holdout_label) + " / " + heat.direction.map(DIRECTION_LABELS)
    row_order = [
        f"{holdout_label(split_name)} / {direction}"
        for split_name in selected_splits
        for direction in DIRECTION_LABELS.values()
    ]
    heat["model_label"] = heat.model.map(model_label)
    pivot = heat.pivot(index="split_label", columns="model_label", values="mean_effect").reindex(row_order)
    pivot = pivot[[name for name in ("FormulaCount-ST", "FP-ST", "SELFIESCross-ST", "SELFIES-ST") if name in pivot]
        + [name for name in pivot if name not in ("FormulaCount-ST", "FP-ST", "SELFIESCross-ST", "SELFIES-ST")]]
    limit = max(float(np.nanmax(np.abs(pivot.values))), 1e-6)
    image = axes[2].imshow(pivot.values, aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
    axes[2].set_yticks(np.arange(len(pivot.index)), pivot.index)
    axes[2].set_xticks(np.arange(len(pivot.columns)), pivot.columns)
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = pivot.iloc[row, column]
            axes[2].text(
                column, row, signed_label(1000 * value), ha="center", va="center", fontsize=8.5,
                color="white" if abs(value) > 0.7 * limit else "#111111",
            )
    axes[2].set_title("Holdouts with the widest spread (labels in 10$^{-3}$)", fontsize=11, pad=8)
    style_axis(axes[2])
    axes[2].text(
        -0.05,
        1.04,
        "C",
        transform=axes[2].transAxes,
        fontsize=14,
        fontweight="bold",
        va="bottom",
    )
    figure.colorbar(image, ax=axes[2], label="RMSE improvement over ST", fraction=0.035, pad=0.02)
    figure.tight_layout(w_pad=2.0)
    return figure


def figure_robustness(root: Path, _: Path) -> plt.Figure:
    profile = require_csv(root / "analyses/robustness/augmentation_effects.csv")
    family = require_csv(root / "analyses/robustness/corruption_family_effects.csv")
    figure, axes = plt.subplots(2, 2, figsize=(PRINT_WIDTH, 7.4))
    for label, profile_name, title, axis in (
        ("A", "clean", "Augmentation, clean source", axes[0, 0]),
        ("B", "all_corrupted", "Augmentation, 25 corruptions", axes[0, 1]),
    ):
        if profile_name == "clean":
            group = profile[profile.profile == "clean"].copy()
        else:
            group = family[(family.family == profile_name) & (family.effect == "augmentation")].copy()
        group = group.sort_values(["model", "direction"]).reset_index(drop=True)
        group["display"] = group.model.map(model_label)
        interval_plot(
            axis,
            group,
            label_column="display",
            value_column="mean_effect",
            low_column="ci95_low",
            high_column="ci95_high",
            fontsize=9.5,
            paired=True,
        )
        axis.set_xlabel("RMSE improvement")
        axis.xaxis.set_major_locator(plt.MaxNLocator(4))
        axis.set_title(title, fontsize=11)
        panel_label(axis, label)
    cross_models = [model for model in family.model.unique() if "cross" in model]
    if len(cross_models) != 1:
        raise RuntimeError(f"Expected one validation-selected string-cross model in robustness results, found {cross_models}")
    cross_model = cross_models[0]
    for label, effect, title, axis in (
        ("C", "augmentation", f"Augmentation, {model_label(cross_model)}", axes[1, 0]),
        ("D", "molecular_prior", f"{model_label(cross_model)} vs ST, augmented", axes[1, 1]),
    ):
        group = family[
            (family.model == cross_model) & (family.effect == effect) & (family.family != "all_corrupted")
        ].copy()
        labels = [name for name in ("baseline", "gaussian", "missing_window", "resolution", "shift", "spikes") if name in set(group.family)]
        group["_family_order"] = group.family.map({name: index for index, name in enumerate(labels)})
        group["_direction_order"] = group.direction.map({name: index for index, name in enumerate(DIRECTION_LABELS)})
        group = group.sort_values(["_family_order", "_direction_order"]).reset_index(drop=True)
        group["display"] = [
            family_name.replace("_", " ").capitalize() if index % len(DIRECTION_LABELS) == 0 else ""
            for index, family_name in enumerate(group.family)
        ]
        interval_plot(
            axis,
            group,
            label_column="display",
            value_column="mean_effect",
            low_column="ci95_low",
            high_column="ci95_high",
            fontsize=9.5,
            paired=True,
        )
        axis.set_xlabel("RMSE improvement")
        axis.set_title(title, fontsize=11)
        panel_label(axis, label)
        if label == "C":
            add_direction_legend(axis, location="lower right")
    # The conditioning effect is about ten times smaller than the Gaussian augmentation effect,
    # so C and D keep separate ranges and D starts at zero.
    axes[1, 1].set_xlim(left=min(0.0, axes[1, 1].get_xlim()[0]))
    for axis in axes.flat:
        axis.xaxis.set_major_locator(MaxNLocator(5))
    figure.tight_layout(w_pad=2.0, h_pad=2.0)
    return figure


def figure_fingerprint_sensitivity(root: Path, _: Path) -> plt.Figure:
    table = require_csv(root / "analyses/fingerprint_sensitivity/controlled_radius_bits.csv")
    figure, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH, 3.6))
    for label, direction, axis in zip("AB", DIRECTION_LABELS, axes):
        pivot = table[table.direction == direction].pivot(index="radius", columns="n_bits", values="rmse_mean")
        image = axis.imshow(pivot.values, cmap="viridis_r", aspect="auto")
        axis.set_xticks(range(len(pivot.columns)), pivot.columns)
        axis.set_yticks(range(len(pivot.index)), pivot.index)
        axis.set_xlabel("Fingerprint bits")
        axis.set_ylabel("Morgan radius")
        axis.set_title(DIRECTION_LABELS[direction])
        for row in range(pivot.shape[0]):
            for column in range(pivot.shape[1]):
                axis.text(
                    column, row, f"{pivot.iloc[row, column]:.4f}", ha="center", va="center", fontsize=9,
                    color="white" if image.norm(pivot.iloc[row, column]) > 0.45 else "black",
                )
        style_axis(axis)
        panel_label(axis, label)
        figure.colorbar(image, ax=axis, label="RMSE")
    figure.tight_layout()
    return figure


def figure_valid_strings(root: Path, _: Path) -> plt.Figure:
    table = require_csv(root / "analyses/valid_strings/valid_enumeration_summary.csv")
    reference_path = root / "analyses/valid_strings/source_only_reference.csv"
    reference = pd.read_csv(reference_path) if reference_path.exists() else None
    models = [name for name in ("smiles_st", "smiles_cross_st", "selfies_st", "selfies_cross_st") if name in set(table.model)]
    figure, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH, 3.7), sharey=True)
    y = np.arange(len(models))
    for label, direction, axis in zip("AB", DIRECTION_LABELS, axes):
        block = table[table.direction == direction].set_index("model").reindex(models)
        color = COLORS[direction]
        axis.hlines(y, block.canonical_rmse_mean, block.randomized_rmse_mean, color="#AAAAAA", linewidth=1.4, zorder=1)
        axis.scatter(block.canonical_rmse_mean, y, color=color, s=36, zorder=3, label="Original strings")
        axis.scatter(
            block.randomized_rmse_mean, y, facecolor="white", edgecolor=color, s=36, zorder=3, label="Randomized strings"
        )
        if reference is not None:
            st = float(reference[reference.direction == direction].st_rmse_mean.iloc[0])
            axis.axvline(st, color="#222222", linestyle="--", linewidth=1.1, label="ST, same molecules")
        axis.set_yticks(y, [model_label(name) for name in models], fontsize=9.5)
        axis.set_ylim(len(models) - 0.5, -0.6)
        axis.set_xlabel("Mean molecule-level RMSE")
        axis.set_title(DIRECTION_LABELS[direction], fontsize=12)
        style_axis(axis, grid=True)
        panel_label(axis, label)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.tight_layout(rect=(0, 0.09, 1, 1), w_pad=2.0)
    # Neutral legend markers, because the point colour differs between the two directions.
    proxies = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#444444", markeredgecolor="#444444"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#444444"),
        Line2D([0], [0], color="#222222", linestyle="--", linewidth=1.1),
    ]
    figure.legend(proxies[: len(handles)], labels, frameon=False, fontsize=9.5, ncol=3, loc="lower center")
    return figure


def figure_compute_cost(root: Path, _: Path) -> plt.Figure:
    table = require_csv(root / "publication_assets/supplementary_data/model_size_and_compute.csv")
    summary = table.groupby("model", as_index=False).agg(
        trainable_parameters=("trainable_parameters", "first"),
        training_seconds_mean=("training_seconds_mean", "mean"),
    )
    figure, axis = plt.subplots(figsize=(PRINT_WIDTH, 5.6))
    annotation_offsets = {
        "selfies_cross_st": (-8, 2), "formula_cross_st": (-8, 2), "null_cross_st": (-8, -2),
        "smiles_cross_st": (-8, 0), "peak_mask_smiles_cross_st": (-8, -9),
        "capacity_st": (-8, 5), "smiles_only": (12, -14),
        "element_count_st": (6, 3), "formula_count_st": (6, -7),
    }
    for _, row in summary.iterrows():
        axis.scatter(
            row.trainable_parameters / 1e6,
            row.training_seconds_mean / 3600,
            s=34,
            color=MODEL_COLORS.get(row.model, "#4C78A8"),
        )
        dx, dy = annotation_offsets.get(row.model, (5, 4))
        axis.annotate(
            model_label(row.model),
            (row.trainable_parameters / 1e6, row.training_seconds_mean / 3600),
            fontsize=8.5,
            xytext=(dx, dy),
            textcoords="offset points",
            ha="right" if dx < 0 or row.model == "smiles_only" else "left",
        )
    axis.set_xlabel("Trainable parameters (million)")
    axis.set_ylabel("Mean training time (h)")
    style_axis(axis, grid=True)
    figure.tight_layout()
    return figure


def figure_attention(root: Path, _: Path) -> plt.Figure:
    paths = sorted((root / "analyses/attention").glob("*/*/seed_42_attention.npz"))
    if not paths:
        raise FileNotFoundError("No cross-attention diagnostic arrays were found.")
    selected = paths[:4]
    matrices = []
    payloads = []
    for path in selected:
        data = np.load(path, allow_pickle=True)
        sample_index = 1 if len(data["sample_rows"]) > 1 else 0
        mask = data["token_mask"][sample_index] > 0
        matrix = data["averaged_attention"][sample_index][:, mask]
        matrices.append(matrix)
        payloads.append((path, data["token_labels"][sample_index][mask]))
    common_max = max(float(np.nanmax(matrix)) for matrix in matrices)
    figure, axes = plt.subplots(2, 2, figsize=(PRINT_WIDTH, 8.0), squeeze=False, sharey=True)
    for label, path, axis in zip("ABCD", selected, axes.flat):
        index = selected.index(path)
        matrix = matrices[index]
        labels = payloads[index][1]
        image = axis.imshow(matrix, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=common_max)
        ticks = np.arange(len(labels))
        axis.set_xticks(ticks, labels, rotation=90)
        patch_centers = np.linspace(500, 4000, 700)[np.minimum(np.arange(matrix.shape[0]) * 32 + 16, 699)]
        y_ticks = np.linspace(0, matrix.shape[0] - 1, 6).round().astype(int)
        axis.set_yticks(y_ticks, [f"{patch_centers[value]:.0f}" for value in y_ticks])
        if index % 2 == 0:
            axis.set_ylabel("Spectral-patch center (cm$^{-1}$)")
        notation = model_label(path.parts[-3])
        direction = DIRECTION_LABELS[path.parts[-2]]
        axis.set_title(f"{notation}, {direction}", fontsize=11)
        style_axis(axis)
        panel_label(axis, label)
    for axis in axes.flat[len(selected) :]:
        axis.set_visible(False)
    figure.subplots_adjust(left=0.09, right=0.88, bottom=0.13, top=0.95, wspace=0.18, hspace=0.50)
    figure.colorbar(image, cax=figure.add_axes((0.905, 0.25, 0.018, 0.60)), label="Mean attention (common scale)")
    return figure


def figure_optimized_context(root: Path, _: Path) -> plt.Figure:
    table = require_csv(root / "analyses/practical_context/optimized_paired_effects_vs_st.csv")
    figure, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH, 4.3), sharex=True, sharey=True)
    for label, direction, axis in zip("AB", DIRECTION_LABELS, axes):
        group = table[table.direction == direction].reset_index(drop=True)
        y = np.arange(len(group))
        axis.errorbar(
            group.mean_effect,
            y,
            xerr=np.vstack([group.mean_effect - group.ci95_low, group.ci95_high - group.mean_effect]),
            fmt="o",
            capsize=3,
            color="#4C78A8",
        )
        axis.axvline(0, color="#222222", linewidth=0.8)
        axis.set_yticks(y, group.model.map(model_label))
        axis.set_xlabel("RMSE improvement over ST")
        axis.set_title(DIRECTION_LABELS[direction])
        style_axis(axis, grid=True)
        panel_label(axis, label)
    figure.tight_layout()
    return figure


def figure_full_generalization(root: Path, _: Path) -> plt.Figure:
    table = require_csv(root / "analyses/generalization/paired_rmse_effects.csv")
    limit = max(float(np.nanmax(np.abs(table.mean_effect))), 1e-6)
    figure, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH, 8.4), sharey=True)
    for label, direction, axis in zip("AB", DIRECTION_LABELS, axes):
        block = table[table.direction == direction]
        pivot = block.pivot(index="split", columns="model", values="mean_effect")
        desired = ["bemis_murcko_scaffold"] + sorted(value for value in pivot.index if value != "bemis_murcko_scaffold")
        pivot = pivot.reindex(desired)
        image = axis.imshow(pivot.values, aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit)
        axis.set_yticks(np.arange(len(pivot.index)), [holdout_label(value) for value in pivot.index])
        axis.set_xticks(np.arange(len(pivot.columns)), [model_label(value) for value in pivot.columns], rotation=35, ha="right")
        axis.axhline(0.5, color="#111111", linewidth=1.2)
        axis.set_title(DIRECTION_LABELS[direction], fontsize=12)
        style_axis(axis); panel_label(axis, label)
    figure.subplots_adjust(left=0.24, right=0.87, bottom=0.14, top=0.94, wspace=0.12)
    figure.colorbar(image, cax=figure.add_axes((0.89, 0.25, 0.018, 0.55)), label="RMSE improvement over ST")
    return figure


def figure_full_corruption_grid(root: Path, _: Path) -> plt.Figure:
    table = require_csv(root / "analyses/robustness/profile_metrics.csv")
    table = table[(table.profile != "clean") & (table.training_mode == "augmented")]
    summary = table.groupby(["profile", "model", "direction"], as_index=False).rmse.mean()
    family_order = ["gaussian", "baseline", "shift", "resolution", "spikes", "missing_window"]
    summary["family"] = summary.profile.str.extract(r"^(gaussian|baseline|shift|resolution|spikes|missing_window)", expand=False)
    summary["family_order"] = summary.family.map({name: index for index, name in enumerate(family_order)})
    summary = summary.sort_values(["family_order", "profile"])
    figure, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH, 8.4), sharey=True)
    images = []
    for label, direction, axis in zip("AB", DIRECTION_LABELS, axes):
        block = summary[summary.direction == direction]
        row_order = block[["profile", "family_order"]].drop_duplicates().sort_values(["family_order", "profile"]).profile
        pivot = block.pivot(index="profile", columns="model", values="rmse").reindex(row_order)
        image = axis.imshow(pivot.values, aspect="auto", cmap="viridis_r")
        images.append(image)
        axis.set_yticks(np.arange(len(pivot.index)), [corruption_label(value) for value in pivot.index])
        axis.set_xticks(np.arange(len(pivot.columns)), [model_label(value) for value in pivot.columns], rotation=35, ha="right")
        families = block[["profile", "family"]].drop_duplicates().set_index("profile").reindex(row_order).family
        boundaries = np.flatnonzero(families.to_numpy()[1:] != families.to_numpy()[:-1]) + 0.5
        for boundary in boundaries:
            axis.axhline(boundary, color="white", linewidth=1.5)
        axis.set_title(DIRECTION_LABELS[direction], fontsize=12)
        style_axis(axis); panel_label(axis, label)
    common_min = min(image.get_clim()[0] for image in images); common_max = max(image.get_clim()[1] for image in images)
    for image in images: image.set_clim(common_min, common_max)
    figure.subplots_adjust(left=0.26, right=0.87, bottom=0.14, top=0.94, wspace=0.12)
    figure.colorbar(images[-1], cax=figure.add_axes((0.89, 0.25, 0.018, 0.55)), label="Global RMSE")
    return figure


def figure_seed_distributions(root: Path, _: Path) -> plt.Figure:
    table = require_csv(root / "analyses/practical_context/optimized_seed_metrics.csv")
    figure, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH, 5.0), sharey=True)
    for label, direction, axis in zip("AB", DIRECTION_LABELS, axes):
        group = table[table.direction == direction]
        models = [model for model in MODEL_LABELS if model in set(group.model)]
        models.extend(sorted(set(group.model) - set(models)))
        for y, model in enumerate(models):
            values = group[group.model == model].rmse.to_numpy(dtype=float)
            axis.scatter(values, np.full(len(values), y), color=MODEL_COLORS.get(model, "#4C78A8"), s=24, alpha=0.85)
            axis.errorbar(np.mean(values), y, xerr=np.std(values, ddof=1), fmt="o", color="#111111", capsize=4, markersize=4)
        axis.set_yticks(np.arange(len(models)), [model_label(model) for model in models])
        axis.set_ylim(len(models) - 0.5, -0.5)
        axis.set_title(DIRECTION_LABELS[direction])
        axis.set_xlabel("Global test RMSE")
        axis.xaxis.set_major_locator(plt.MaxNLocator(5))
        style_axis(axis, grid=True)
        panel_label(axis, label)
    figure.tight_layout(w_pad=2.0)
    return figure


def figure_hyperparameter_search(root: Path, _: Path) -> plt.Figure:
    table = require_csv(root / "analyses/hyperparameter_search/optimized_tuning.csv")
    figure, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH, 5.0), sharex=True, sharey=True)
    for label, direction, axis in zip("AB", DIRECTION_LABELS, axes):
        group = table[table.direction == direction]
        models = [model for model in MODEL_LABELS if model in set(group.model)]
        models.extend(sorted(set(group.model) - set(models)))
        values = [group[group.model == model].validation_rmse.to_numpy() for model in models]
        axis.boxplot(values, vert=False, labels=[model_label(model) for model in models], showfliers=False)
        axis.set_title(DIRECTION_LABELS[direction])
        axis.set_ylim(len(models) + 0.5, 0.5)
        axis.set_xlabel("Validation RMSE across 48 trials")
        axis.xaxis.set_major_locator(plt.MaxNLocator(5))
        style_axis(axis, grid=True)
        panel_label(axis, label)
    figure.tight_layout()
    return figure


def figure_inversion_symmetry(root: Path, _: Path) -> plt.Figure:
    detail = pd.read_csv(root / "analyses/chemical_resolution/per_molecule_chemical_effects.csv.gz")
    group = detail[
        detail.approximately_centrosymmetric.astype(bool)
        & detail.model.isin(["fp_st", "smiles_cross_st", "selfies_cross_st"])
    ].copy()
    if group.empty:
        raise ValueError("Approximate inversion-symmetry audit is missing.")
    figure, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH, 4.0), sharey=True)
    for label, direction, axis in zip("AB", DIRECTION_LABELS, axes):
        block = group[group.direction == direction].copy()
        models = [name for name in ["fp_st", "smiles_cross_st", "selfies_cross_st"] if name in set(block.model)]
        for y, model in enumerate(models):
            values = block[block.model == model].rmse_gain_vs_st.to_numpy(dtype=float)
            jitter = np.linspace(-0.12, 0.12, len(values))
            axis.scatter(values, y + jitter, s=13, alpha=0.60, color=MODEL_COLORS[model])
            center, low, high = _mean_t_interval(pd.Series(values))
            axis.errorbar(center, y, xerr=[[center-low], [high-center]], fmt="D", color="#111111", capsize=4, markersize=4)
        axis.set_yticks(np.arange(len(models)), [model_label(model) for model in models])
        axis.set_ylim(len(models) - 0.5, -0.5)
        axis.axvline(0, color="#222222", linewidth=0.8)
        axis.set_xlabel("RMSE improvement over ST")
        axis.xaxis.set_major_locator(plt.MaxNLocator(5))
        axis.set_title(DIRECTION_LABELS[direction])
        style_axis(axis, grid=True)
        panel_label(axis, label)
    figure.tight_layout()
    return figure


def figure_directional_representative_spectra(root: Path, _: Path) -> plt.Figure:
    analysis_dir = root / "analyses" / "representative_performance"
    data = np.load(analysis_dir / "representative_spectra.npz", allow_pickle=False)
    metadata = require_csv(analysis_dir / "representative_selection.csv").set_index("direction")
    figure, axes = plt.subplots(2, 2, figsize=(PRINT_WIDTH, 5.8), sharex=True, sharey=True)
    for row_index, direction in enumerate(DIRECTION_LABELS):
        frequency = data[f"{direction}_frequency"]
        source = data[f"{direction}_source"]
        target = data[f"{direction}_target"]
        prediction = data[f"{direction}_prediction"]
        model = str(data[f"{direction}_model"])
        record = metadata.loc[direction]
        source_name, target_name = (
            ("IR", "Raman") if direction == "ir_to_raman" else ("Raman", "IR")
        )

        source_axis, target_axis = axes[row_index]
        source_axis.plot(frequency, source, color="#7A7A7A", linewidth=1.0)
        source_axis.set_title(f"{DIRECTION_LABELS[direction]}: computed {source_name} source")
        source_axis.set_ylabel("Relative intensity")
        source_axis.text(
            0.02,
            0.92,
            f"{formula_label(record['formula'])}  |  median-error molecule",
            transform=source_axis.transAxes,
            fontsize=9,
            va="top",
        )

        target_axis.plot(frequency, target, color="#222222", linewidth=1.1, label="Computed target")
        target_axis.plot(
            frequency,
            prediction,
            color=MODEL_COLORS.get(model, COLORS[direction]),
            linewidth=1.0,
            alpha=0.92,
            label=model_label(model),
        )
        target_axis.set_title(f"Computed {target_name} target and prediction")
        target_axis.legend(frameon=False, fontsize=9, loc="upper right")
        target_axis.text(
            0.02,
            0.92,
            f"seed {int(record['representative_seed'])}; RMSE {record['selected_seed_rmse']:.4f}",
            transform=target_axis.transAxes,
            fontsize=9,
            va="top",
        )
        for axis in (source_axis, target_axis):
            axis.set_ylim(-0.03, 1.42)
            axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            axis.set_xlabel("Wavenumber (cm$^{-1}$)")
            style_axis(axis)
    for label, axis in zip("ABCD", axes.flat):
        panel_label(axis, label)
    figure.tight_layout()
    return figure


def figure_directional_error_distributions(root: Path, _: Path) -> plt.Figure:
    table = require_csv(
        root
        / "analyses"
        / "representative_performance"
        / "per_molecule_error_distributions.csv.gz"
    )
    figure, axes = plt.subplots(1, 2, figsize=(PRINT_WIDTH, 4.0), sharey=True)
    for label, direction, axis in zip("AB", DIRECTION_LABELS, axes):
        block = table[table.direction == direction]
        if block.empty:
            raise ValueError(f"Missing per-molecule error distribution for {direction}.")
        values = block.five_seed_mean_rmse.to_numpy(dtype=float)
        model = str(block.model.iloc[0])
        median, percentile_90 = np.quantile(values, [0.5, 0.9])
        axis.hist(
            values,
            bins=70,
            color=MODEL_COLORS.get(model, COLORS[direction]),
            alpha=0.78,
            edgecolor="white",
            linewidth=0.25,
        )
        axis.axvline(median, color="#222222", linewidth=1.1, label=f"Median {median:.4f}")
        axis.axvline(
            percentile_90,
            color="#222222",
            linewidth=1.0,
            linestyle="--",
            label=f"90th percentile {percentile_90:.4f}",
        )
        axis.set_yscale("log")
        axis.set_xlabel("Molecule-level RMSE")
        axis.set_title(f"{DIRECTION_LABELS[direction]}: {model_label(model)}")
        axis.legend(frameon=False, fontsize=8.5, loc="upper right")
        style_axis(axis)
        panel_label(axis, label)
    axes[0].set_ylabel("Molecule count (log scale)")
    figure.tight_layout()
    return figure


def build_compact_tables(root: Path, table_dir: Path, supplementary_dir: Path) -> list[Path]:
    outputs = []
    matched_source = supplementary_dir / "hierarchical_rmse_effects.csv"
    if not matched_source.exists():
        matched_source = supplementary_dir / "paired_molecular_information_effects.csv"
    scaffold_source = supplementary_dir / "scaffold_cluster_bootstrap_effects.csv"
    sources = {
        "table_01_matched_effects.csv": matched_source,
        "table_02_scaffold_generalization.csv": scaffold_source,
    }
    for name, source in sources.items():
        table = require_csv(source)
        destination = table_dir / name
        table.to_csv(destination, index=False)
        outputs.append(destination)
    candidate_source = require_csv(root / "analyses/candidate_ranking/candidate_ranking_summary.csv")
    candidate_columns = [
        "model",
        "direction",
        "n_queries",
        "top1_accuracy",
        "mean_reciprocal_rank",
        "normalized_rank",
        "top5_accuracy",
    ]
    candidate = candidate_source[candidate_columns].copy()
    candidate_supplement = supplementary_dir / "same_formula_candidate_ranking.csv"
    candidate.to_csv(candidate_supplement, index=False)
    candidate.insert(0, "section", "candidate_ranking")
    robustness = require_csv(supplementary_dir / "source_corruption_effects.csv")
    robustness = robustness[robustness.profile != "clean"].groupby(["model", "direction"], as_index=False).mean(numeric_only=True)
    robustness.insert(0, "section", "noise_augmentation")
    combined = pd.concat([candidate, robustness], ignore_index=True, sort=False)
    combined_path = table_dir / "table_03_candidate_and_robustness.csv"
    combined.to_csv(combined_path, index=False)
    outputs.append(combined_path)
    provenance = pd.DataFrame(
        [
            ("optimized random performance", "canonical-SMILES random test", "optimized", "42-46", "global RMSE; seed SD"),
            ("controlled information effects", "canonical-SMILES random test", "matched", "42-46", "seed-and-molecule hierarchical bootstrap"),
            ("frequency scaffold", "canonical-SMILES random test", "matched/deterministic", "42-46 or deterministic", "global RMSE"),
            ("chemical slices", "canonical-SMILES random test", "matched", "42-46", "molecule-level effect and slice count"),
            ("valid strings", "fixed 5,000-molecule subset", "matched", "42", "enumeration distribution"),
            ("attention", "selected random-test examples", "matched", "42", "qualitative diagnostic"),
            ("candidate ranking", "exact-formula candidate groups", "matched", "42-46 for conditioned models; 42 for controls", "seed-and-formula-group or formula-group bootstrap"),
            ("scaffold extrapolation", "Bemis-Murcko scaffold test", "carry-forward", "42-46", "seed-and-scaffold hierarchical bootstrap"),
            ("targeted holdouts", "24 overlapping chemical holdouts", "carry-forward", "42-46", "mean/median/range/sign count"),
            ("source corruption", "clean plus 25 corrupted profiles", "carry-forward", "42-46", "paired molecule effect conditional on seeds"),
        ],
        columns=["analysis", "partition_or_input", "configuration_source", "seeds", "uncertainty_unit"],
    )
    provenance_path = supplementary_dir / "analysis_provenance.csv"
    provenance.to_csv(provenance_path, index=False)
    outputs.append(provenance_path)
    return outputs


def require_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Required publication input is missing: {path}")
    table = pd.read_csv(path)
    if table.empty:
        raise ValueError(f"Required publication input is empty: {path}")
    return table


def save_figure(figure: plt.Figure, base: Path) -> list[Path]:
    outputs = [base.with_suffix(".png"), base.with_suffix(".pdf")]
    figure.savefig(outputs[0], dpi=500, bbox_inches="tight", facecolor="white")
    figure.savefig(outputs[1], bbox_inches="tight", facecolor="white")
    return outputs


def assert_neutral_output_tree(root: Path) -> None:
    offending = []
    for path in root.rglob("*"):
        relative = str(path.relative_to(root)).lower()
        if any(term in relative for term in FORBIDDEN_OUTPUT_TERMS):
            offending.append(relative)
    if offending:
        raise RuntimeError(f"Forbidden publication-path labels detected: {offending[:10]}")
