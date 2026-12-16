"""Creates the learning curves, confusion matrices, and example predictions graphs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter
from PIL import Image, ImageOps


MODELS = {
    "scratch": ("Scratch CNN", "#9C3F16"),
    "transfer": ("ResNet-18", "#1D5896"),
}
INK = "#202C37"
GRID = "#D8E1E8"


def _save(figure, filename):
    figure.savefig(filename, dpi=240, facecolor="white")
    plt.close(figure)


def _learning_curves(output_dir, histories, head_epochs):
    figure, axes = plt.subplots(1, 2, figsize=(6.5, 2.25))
    figure.subplots_adjust(left=0.093, right=0.984, bottom=0.34, top=0.87, wspace=0.25)
    for axis, metric, title, scale in zip(
        axes, ("loss", "accuracy"), ("Cross-entropy loss", "Accuracy"), (1, 100)
    ):
        for model, history in histories.items():
            name, color = MODELS[model]
            epochs = [row["epoch"] for row in history]
            for split, suffix, style, marker in (
                ("train", "train", "-", "o"), ("val", "validation", "--", "s")
            ):
                axis.plot(
                    epochs,
                    [row[f"{split}_{metric}"] * scale for row in history],
                    color=color,
                    linestyle=style,
                    marker=marker,
                    markersize=2.7,
                    linewidth=1.3,
                    label=f"{name} {suffix}",
                )
        if metric == "accuracy":
            axis.set_ylim(0, 100)
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        if any(row["epoch"] > head_epochs for row in histories["transfer"]):
            axis.axvline(head_epochs + 0.5, color="#66727D", linestyle=":", linewidth=0.9)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.tick_params(axis="both", labelsize=8, length=3, colors=INK)
        axis.set_title(title, fontsize=10, fontweight="bold", color=INK)
        axis.set_xlabel("Epoch", fontsize=8, color=INK, labelpad=3)
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["right", "top"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.05),
        ncol=4,
        frameon=False,
        fontsize=7.3,
        columnspacing=1.15,
    )
    if any(row["epoch"] > head_epochs for row in histories["transfer"]):
        figure.text(
            0.5,
            0.029,
            f"Dotted line marks the start of ResNet-18 backbone fine-tuning at epoch {head_epochs + 1}.",
            ha="center",
            va="center",
            fontsize=7.1,
            color=INK,
        )
    _save(figure, output_dir / "learning_curves.png")


def _confusion_matrices(output_dir, classes, evaluations):
    figure = plt.figure(figsize=(6.5, 3.28))
    grid = figure.add_gridspec(
        1,
        3,
        width_ratios=(1, 1, 0.047),
        left=0.075,
        right=0.907,
        bottom=0.34,
        top=0.92,
        wspace=0.20,
    )
    positions = np.arange(len(classes))
    ticks = [str(i + 1) for i in positions]
    for index, (model, (name, _)) in enumerate(MODELS.items()):
        axis = figure.add_subplot(grid[0, index])
        counts = np.asarray(evaluations[model]["matrix"])
        totals = counts.sum(axis=1, keepdims=True)
        percentages = np.divide(
            counts * 100.0, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0
        )
        image = axis.imshow(percentages, cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
        axis.set_title(name, fontsize=10, fontweight="bold", color=INK)
        axis.set_xticks(positions, ticks, rotation=90)
        axis.set_yticks(positions, ticks)
        axis.tick_params(axis="both", labelsize=6.3, length=0, pad=2, colors=INK)
        axis.set_xlabel("Predicted class", fontsize=8, color=INK, labelpad=3)
        if index == 0:
            axis.set_ylabel("Actual class", fontsize=8, color=INK, labelpad=3)
    colorbar = figure.colorbar(image, cax=figure.add_subplot(grid[0, 2]), ticks=[0, 25, 50, 75, 100])
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    colorbar.ax.tick_params(labelsize=7, length=2, colors=INK)
    colorbar.set_label("Share of actual class", fontsize=7.4, color=INK, labelpad=5)

    for index, name in enumerate(classes):
        column, row = divmod(index, 5)
        figure.text(
            0.047 + column * 0.247,
            0.172 - row * 0.034,
            f"{index + 1:2d}  {name.replace('_', ' ')}",
            fontsize=7.4,
            color=INK,
        )
    _save(figure, output_dir / "confusion_matrices.png")


def _prediction_examples(output_dir, evaluations):
    figure, axes = plt.subplots(1, 4, figsize=(6.5, 2.04))
    figure.subplots_adjust(left=0.025, right=0.975, bottom=0.27, top=0.85, wspace=0.12)
    for model_index, (model, (name, _)) in enumerate(MODELS.items()):
        figure.text(0.25 + model_index * 0.5, 0.925, name, ha="center", fontsize=10,
                    fontweight="bold", color=INK)
        samples = evaluations[model]["examples"]
        for slot, want_correct in enumerate((True, False)):
            axis = axes[2 * model_index + slot]
            axis.set_axis_off()
            example = next(
                (item for item in samples if (item["actual"] == item["predicted"]) == want_correct),
                None,
            )
            if example is None:
                outcome = "correct" if want_correct else "incorrect"
                axis.text(0.5, 0.5, f"No {outcome}\nprediction", ha="center", va="center",
                          transform=axis.transAxes, fontsize=8, color=INK)
                continue

            with Image.open(example["path"]) as photo:
                oriented = ImageOps.exif_transpose(photo).convert("RGB")
                image = ImageOps.fit(oriented, (160, 160), method=Image.Resampling.BILINEAR)
                axis.imshow(image)
            center = (axis.get_position().x0 + axis.get_position().x1) / 2
            actual = example["actual"].replace("_", " ")
            predicted = example["predicted"].replace("_", " ")
            color = "#206242" if want_correct else "#9A372B"
            figure.text(center, 0.186, f"Actual: {actual}", ha="center", fontsize=7.3, color=INK)
            figure.text(center, 0.112, f"Pred: {predicted}", ha="center", fontsize=7.3, color=color)
            figure.text(center, 0.038, f"Confidence: {example['confidence']:.1%}", ha="center",
                        fontsize=7, color=INK)
    _save(figure, output_dir / "prediction_examples.png")


def write_plots(output_dir: Path, classes, histories, evaluations, head_epochs=2):
    """Write all three figures using saved epoch metrics and held-out predictions."""
    _learning_curves(output_dir, histories, head_epochs)
    _confusion_matrices(output_dir, classes, evaluations)
    _prediction_examples(output_dir, evaluations)
