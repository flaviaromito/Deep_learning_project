"""Diagnostica delle predizioni esportate da `main.py eval --save-preds`."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import numpy as np

from src.contract import N_FUTURE, QUANTILES, TARGET_SHORT_NAMES
from src.eval import DEFAULT_EVAL_SPLITS, _forecast_season, load_predictions_npz
from src.metrics import metrics


DAY_BINS = ("1–7", "8–14", "15–21", "22–28", "29+")
NDVI_BINS = ("<0.30", "0.30–<0.55", "0.55–<0.72", "≥0.72")
SEASONS = ("Inverno", "Primavera", "Estate", "Autunno")
UNKNOWN = "Sconosciuto"
NDVI_DROP = -0.20
DROP_GROUPS = ("Calo NDVI < −0.20", "ΔNDVI ≥ −0.20")
SPLIT_COLORS = {"id": "#16735d", "ood_s": "#a24d0d", "ood_t": "#4b5eb4", "val": "#666666"}


def _bin_labels(values: np.ndarray, cutoffs: Sequence[float], labels: Sequence[str]) -> np.ndarray:
    groups = np.asarray(labels)[np.digitize(values, cutoffs)]
    return np.where(np.isfinite(values), groups, UNKNOWN)


def analyze_split(data: dict[str, np.ndarray], split: str) -> list[dict]:
    target = data["target_raw"].astype(np.float64)
    prediction = data["preds_raw"].astype(np.float64)
    valid = ~data["target_mask"] & np.isfinite(target) & (np.abs(target) <= 1.0)
    last_obs = data["last_obs_raw"].astype(np.float64)
    days_key = "target_days" if "target_days" in data else "target_delta_t"
    days = data[days_key].astype(np.float64)
    known_days = np.isfinite(days) & (days > 0) & (days == np.floor(days))
    if not known_days.any():
        raise ValueError(f"{split}: giorni dal t0 assenti. Riesportare con main.py eval --save-preds.")
    days = np.where(known_days, days, np.nan)
    day_bins = _bin_labels(days, (8, 15, 22, 29), DAY_BINS)
    ndvi_idx = TARGET_SHORT_NAMES.index("NDVI")
    ndvi = last_obs[:, ndvi_idx]
    regimes = _bin_labels(ndvi, (0.30, 0.55, 0.72), NDVI_BINS)
    change = target[..., ndvi_idx] - ndvi[:, None]
    drops = np.where(change < NDVI_DROP, *DROP_GROUPS)
    drops = np.where(valid[..., ndvi_idx] & np.isfinite(ndvi[:, None]), drops, UNKNOWN)
    dates = data.get("forecast_date", np.full(len(target), ""))
    seasons = np.array([_forecast_season(str(day)) for day in dates])
    season_year = np.array([
        f"{season} {day[:4]}" if season in SEASONS else UNKNOWN
        for day, season in zip(dates, seasons)
    ])
    steps = np.broadcast_to(np.arange(1, N_FUTURE + 1), days.shape)
    groups = [("totale", "Tutti", np.ones(days.shape, dtype=bool))]
    groups.extend(("passo", str(step), steps == step) for step in range(1, N_FUTURE + 1))
    for label in (*DAY_BINS, UNKNOWN):
        at_days = day_bins == label
        groups.append(("giorni", label, at_days))
        groups.extend(
            ("passo_giorni", f"{step} / {label}", at_days & (steps == step))
            for step in range(1, N_FUTURE + 1)
        )
    groups.extend(("regime_ndvi_t0", label, regimes[:, None] == label) for label in (*NDVI_BINS, UNKNOWN))
    groups.extend(("variazione_ndvi", label, drops == label) for label in np.unique(drops))
    groups.extend(("stagione", label, seasons[:, None] == label) for label in np.unique(seasons))
    groups.extend(("stagione_anno", label, season_year[:, None] == label) for label in np.unique(season_year))

    rows = []
    for grouping, label, selection in groups:
        for c, name in enumerate(TARGET_SHORT_NAMES):
            keep = valid[..., c] & selection
            sample_idx, _ = np.nonzero(keep)
            if not sample_idx.size:
                continue
            y = target[..., c][keep]
            p = prediction[..., c, :][keep]
            naive = last_obs[sample_idx, c]
            scores = metrics(p[:, None, :], y[:, None], naive, QUANTILES)
            residual = p[:, 1] - y
            paired = np.isfinite(naive)
            paired_mae = np.abs(residual[paired]).mean() if paired.any() else np.nan
            naive_mae = scores["naive_mae"]
            if paired.any() and np.all(y[paired] == naive[paired]):
                naive_mae = 0.0
            selected_days = days[keep]
            known_selected_days = selected_days[np.isfinite(selected_days)]
            rows.append({
                "split": split,
                "indice": name,
                "raggruppamento": grouping,
                "gruppo": label,
                "n_target": len(y),
                "n_finestre": len(np.unique(sample_idx)),
                "giorni_mediani": np.median(known_selected_days) if known_selected_days.size else np.nan,
                "mae": scores["mae"],
                "rmse": scores["rmse"],
                "bias": residual.mean(),
                "n_persistenza": int(paired.sum()),
                "mae_persistenza": naive_mae,
                "mase": paired_mae / naive_mae if naive_mae > 0 else np.nan,
                "crps": scores["crps"],
                "copertura_80": scores["coverage"],
                "sotto_q10": (y < p[:, 0]).mean(),
                "sopra_q90": (y > p[:, -1]).mean(),
                "ampiezza_media": scores["interval_width"],
            })
    return rows


def _plot_days(rows: list[dict], splits: Sequence[str], label: str, output: Path) -> None:
    from matplotlib.ticker import PercentFormatter

    from src.eval_plots import _figure

    by_day = {
        (row["split"], row["indice"], row["gruppo"]): row
        for row in rows if row["raggruppamento"] == "giorni"
    }
    fig = _figure(11.5, 6.8)
    axes = fig.subplots(2, len(TARGET_SHORT_NAMES), sharex=True, sharey="row")
    for c, name in enumerate(TARGET_SHORT_NAMES):
        axes[0, c].set_title(name, loc="left", weight="bold")
        for r, metric in enumerate(("mae", "copertura_80")):
            ax = axes[r, c]
            ax.grid(axis="y", alpha=0.25)
            for split in splits:
                values = [by_day.get((split, name, group), {}).get(metric, np.nan) for group in DAY_BINS]
                ax.plot(DAY_BINS, values, marker="o", color=SPLIT_COLORS.get(split), label=split)
            if r == 1:
                ax.axhline(0.8, color="#555555", linestyle="--", label="Nominale (80%)")
                ax.set_ylim(0, 1.02)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].set_ylabel("MAE della mediana")
    axes[1, 0].set_ylabel("Copertura q10–q90")
    axes[1, len(TARGET_SHORT_NAMES) // 2].set_xlabel("Giorni effettivi da t₀")
    fig.suptitle(f"Errore e copertura per giorni di anticipo · {label}", fontsize=15, weight="bold")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False)
    fig.savefig(output, dpi=180)


def _plot_ndvi(rows: list[dict], splits: Sequence[str], label: str, output: Path) -> None:
    from matplotlib.ticker import PercentFormatter

    from src.eval_plots import _figure

    by_group = {
        (row["split"], row["raggruppamento"], row["gruppo"]): row
        for row in rows if row["indice"] == "NDVI"
    }
    fig = _figure(10.5, 4.7)
    regime, drops = fig.subplots(1, 2)
    for ax, grouping, bins, metric in (
        (regime, "regime_ndvi_t0", NDVI_BINS, "mae"),
        (drops, "variazione_ndvi", DROP_GROUPS, "sotto_q10"),
    ):
        positions = np.arange(len(bins))
        width = 0.75 / len(splits)
        for i, split in enumerate(splits):
            values = [by_group.get((split, grouping, group), {}).get(metric, np.nan) for group in bins]
            offset = (i - (len(splits) - 1) / 2) * width
            ax.bar(positions + offset, values, width, color=SPLIT_COLORS.get(split), label=split)
        ax.set_xticks(positions, bins)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
    regime.set(xlabel="Ultimo NDVI osservato", ylabel="MAE della mediana")
    drops.set(xlabel="Variazione osservata rispetto al NDVI iniziale", ylabel="Osservazioni sotto q10", ylim=(0, 1))
    drops.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle(f"Errore NDVI per stato iniziale e cali osservati · {label}", fontsize=14, weight="bold")
    handles, labels = regime.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(splits), frameon=False)
    fig.savefig(output, dpi=180)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions_dir", type=Path, help="cartella dei file di predizioni .npz")
    parser.add_argument("--raw", action="store_true", help="usa le predizioni senza CQR")
    parser.add_argument("--cqr-days", action="store_true", help="usa le predizioni con CQR per fascia di giorni")
    parser.add_argument("--splits", nargs="+", default=DEFAULT_EVAL_SPLITS)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--label", default=None, help="nome del modello da mostrare nel grafico")
    args = parser.parse_args(argv)
    if args.raw and args.cqr_days:
        parser.error("Specificare al più uno tra --raw e --cqr-days.")
    if args.raw:
        prefix, suffix, default_sub = "predictions", "", "error_analysis_raw"
    elif args.cqr_days:
        prefix, suffix, default_sub = "predictions_cqr_days", "+cqr_days", "error_analysis_cqr_days"
    else:
        prefix, suffix, default_sub = "predictions_cqr", "+cqr", "error_analysis_cqr"
    label = args.label or args.predictions_dir.name + suffix
    output = args.output_dir or args.predictions_dir / default_sub
    rows = []
    try:
        for split in args.splits:
            path = args.predictions_dir / f"{prefix}_{split}.npz"
            rows.extend(analyze_split(load_predictions_npz(path), split))
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(str(error))
    if not rows:
        parser.error("Nessun target valido negli split richiesti.")

    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "metriche_per_gruppo.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_path = output / "errore_per_orizzonte.png"
    _plot_days(rows, args.splits, label, plot_path)
    regime_path = output / "errori_ndvi.png"
    _plot_ndvi(rows, args.splits, label, regime_path)
    print(csv_path)
    print(plot_path)
    print(regime_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
