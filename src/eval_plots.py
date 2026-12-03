"""Figure PNG per la valutazione, salvate anche senza un display."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from src.contract import TARGET_SHORT_NAMES

if TYPE_CHECKING:
    from src.eval import PredictionSet


TARGET_COLORS = ("#16735d", "#a24d0d", "#4b5eb4")


def _figure(width: float, height: float) -> Figure:
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def _plot_coverage(report: Mapping[str, Any], split: str, output: Path) -> None:
    fig = _figure(7.5, 4.3)
    ax = fig.subplots()
    steps = report["horizon_order"]
    values = np.asarray(report["by_horizon_target"]["coverage_80"], dtype=float)
    for c, (name, color) in enumerate(zip(TARGET_SHORT_NAMES, TARGET_COLORS)):
        ax.plot(steps, values[:, c], marker="o", color=color, label=name)
    ax.axhline(0.8, color="#555555", linestyle="--", label="Copertura nominale (80%)")
    ax.set(title=f"{split} · Copertura dell’intervallo q10–q90",
           xlabel="Passo di previsione", ylabel="Copertura osservata",
           xticks=steps, ylim=(0, 1.03))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower center", ncols=2)
    fig.savefig(output, dpi=150)


def _plot_group_mae(
    groups: Mapping[str, Any],
    order: list[str],
    title: str,
    output: Path,
) -> None:
    fig = _figure(8, max(3.2, 1.7 + 0.53 * len(order)))
    ax = fig.subplots()
    positions = np.arange(len(order))
    bar_width = 0.23
    for c, (name, color) in enumerate(zip(TARGET_SHORT_NAMES, TARGET_COLORS)):
        values = np.asarray([groups[label]["by_target"][name]["mae"] for label in order], dtype=float)
        bars = positions + (c - 1) * bar_width
        valid = np.isfinite(values)
        ax.barh(bars[valid], values[valid], height=bar_width, color=color, label=name)
    labels = [f"{label} (n={groups[label]['n_samples']})" for label in order]
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set(title=title, xlabel="MAE della mediana (scala originale)", xlim=(0, None))
    ax.grid(axis="x", alpha=0.25)
    fig.legend(loc="outside lower center", ncols=3)
    fig.savefig(output, dpi=150)


def _plot_intervals(split: str, predictions: PredictionSet, preds_raw: np.ndarray, output: Path) -> None:
    metadata = predictions.metadata
    if metadata is None:
        return
    valid = ~predictions.target_mask & np.isfinite(predictions.target_raw)
    eligible = np.flatnonzero(valid.any(axis=(1, 2)))
    fig = _figure(10.5, max(3.4, 1.35 + 2.15 * min(3, eligible.size)))
    fig.suptitle(f"{split} · Previsioni e intervalli q10–q90 su finestre di esempio")
    if not eligible.size:
        fig.text(0.5, 0.5, "Nessuna finestra con osservazioni valide", ha="center")
        fig.savefig(output, dpi=150)
        return

    # Il campione dipende dai target e non dagli errori del modello.
    examples = np.sort(np.random.default_rng(42).choice(eligible, size=min(3, eligible.size), replace=False))
    axes = fig.subplots(len(examples), len(TARGET_SHORT_NAMES), squeeze=False, sharey="col")
    for row, i in enumerate(examples):
        days = metadata.target_days[i]
        for c, (name, ax) in enumerate(zip(TARGET_SHORT_NAMES, axes[row])):
            lo, med, hi = preds_raw[i, :, c].T
            observed = np.where(valid[i, :, c], predictions.target_raw[i, :, c], np.nan)
            ax.fill_between(days, lo, hi, color="#a8cfeb", label="Intervallo q10–q90")
            ax.plot(days, med, color="#175989", marker="o", label="Mediana prevista")
            ax.plot(days, observed, color="#9b4518", marker="D", label="Osservato")
            ax.set(xticks=days)
            ax.grid(alpha=0.2)
            if row == 0:
                ax.set_title(name)
        axes[row, 0].set_ylabel(f"{predictions.areas[i]}\nCampione {metadata.sample_indices[i]}")
    axes[-1, len(TARGET_SHORT_NAMES) // 2].set_xlabel("Giorni dalla fine dello storico")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    fig.savefig(output, dpi=150)


def plot_split(
    split: str,
    report: Mapping[str, Any],
    predictions: PredictionSet,
    preds_raw: np.ndarray,
    output_dir: Path,
) -> None:
    """Salva copertura, MAE stratificato e intervalli per uno split."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_coverage(report, split, output_dir / "coverage.png")
    climate_plot = output_dir / "mae_by_climate.png"
    if climates := report.get("by_climate"):
        _plot_group_mae(climates, sorted(climates), f"{split} · MAE per classe climatica", climate_plot)
    else:
        climate_plot.unlink(missing_ok=True)
    seasons = report["by_season"]
    season_order = [s for s in ("Inverno", "Primavera", "Estate", "Autunno", "Sconosciuta") if s in seasons]
    _plot_group_mae(seasons, season_order, f"{split} · MAE per stagione a fine storico", output_dir / "mae_by_season.png")
    _plot_intervals(split, predictions, preds_raw, output_dir / "prediction_intervals.png")


def plot_training_history(history_path: Path, output: Path) -> None:
    """Legge la history del checkpoint, se disponibile, e disegna le loss."""
    if not history_path.is_file():
        return
    history = json.loads(history_path.read_text(encoding="utf-8"))
    epochs = history["epochs"]
    if not epochs:
        return

    fig = _figure(7.5, 4.2)
    ax = fig.subplots()
    steps = [entry["epoch"] for entry in epochs]
    ax.plot(steps, [entry["train_loss"] for entry in epochs], marker=".", color="#175989", label="Train")
    ax.plot(steps, [entry["val_loss"] for entry in epochs], marker=".", color="#9b4518", label="Validazione")
    best = history["best_epoch"]
    if best in steps:
        ax.axvline(best, color="#555555", linestyle="--", label=f"Epoca migliore ({best})")
    ax.set(title="Loss di training e validazione", xlabel="Epoca", ylabel="Loss")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(alpha=0.25)
    ax.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
