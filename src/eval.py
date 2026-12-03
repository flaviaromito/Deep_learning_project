"""Valutazione dei modelli addestrati sugli split id / ood_s / ood_t.

Flusso per ogni checkpoint (`runs/<nome>/best.pt`):

1. ricrea il modello con la configurazione salvata nel checkpoint
   (`load_model_from_checkpoint`), quindi preprocessing e architettura
   coincidono sempre con quelli usati in addestramento;
2. costruisce i DataLoader degli split richiesti con lo scaler del SOLO train;
3. calcola le predizioni `(B, 3, 3, 3)` e le riporta sulla scala originale
   degli indici con l'inversa dello scaler (`inverse_transform_predictions`);
4. confronta con `batch["target_raw"]` calcolando le metriche della traccia
   (src/metrics.py): RMSE, MAE, WMAPE, MASE sulla mediana; Pinball, CRPS e
   copertura dell'intervallo 80% sui quantili. Le metriche sono riportate
   complessive, per indice (NDVI/GNDVI/EVI), per (step, indice) e come
   macro-media per area (ogni area pesa uguale, utile su ood_s);
5. scrive `runs/<nome>/eval/metrics.json` e una tabella riassuntiva
   `summary.csv` / `summary.md` che confronta tutti i checkpoint valutati;
6. salva i grafici diagnostici accanto al report, salvo `--no-plots`.

Scala della MASE
----------------
La traccia non fissa la scala. Usiamo il MAE della baseline di persistenza
(previsione = ultima osservazione clear-sky, per tutti e 3 gli step) calcolato
sull'INTERO split di train, separatamente per NDVI, GNDVI ed EVI. È un
riferimento fisso, indipendente dal modello e privo di leakage (solo train):
MASE < 1 significa "meglio della persistenza sul train". Il valore viene
salvato in `runs/mase_scale_train.json` e riutilizzato nelle valutazioni
successive.

Uso da riga di comando (vedi main.py):

    python main.py eval runs/transformer_f31/best.pt
    python main.py eval runs/*/best.pt --splits id ood_s ood_t
"""

from __future__ import annotations

import csv
import dataclasses
import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from src.config import PROJECT_ROOT
from src.contract import QUANTILES, TARGET_SHORT_NAMES, move_batch_to_device
from src.metrics import coverage, crps, evaluate_predictions, mae, mase, pinball, rmse, wmape

DEFAULT_EVAL_SPLITS: tuple[str, ...] = ("id", "ood_s", "ood_t")
MASE_SCALE_FILE = "mase_scale_train.json"
METRICS_FILE = "metrics.json"

# Metriche riportate nelle tabelle riassuntive (nome, sezione del report).
SUMMARY_METRICS: tuple[str, ...] = ("rmse", "mae", "wmape", "mase", "pinball", "crps", "coverage_80")


# =============================================================================
# 1. Predizioni
# =============================================================================


@dataclass
class ForecastMetadata:
    climates: list[str]
    dates: list[str | None]
    sample_indices: np.ndarray
    target_days: np.ndarray   # (N, H), giorni dopo t0


@dataclass
class PredictionSet:
    """Predizioni di un modello su uno split, insieme ai target e ai metadati.

    `preds` è nella scala in cui lavora il modello (normalizzata se
    `preprocessing.normalize_targets` è True); `target_raw` è sempre sulla
    scala originale degli indici.
    """

    preds: np.ndarray        # (N, H, C, Q)
    target_raw: np.ndarray   # (N, H, C)
    target_mask: np.ndarray  # (N, H, C) bool, True = target da escludere
    areas: list[str]         # (N,)
    metadata: ForecastMetadata | None = None

    def __len__(self) -> int:
        return int(self.preds.shape[0])


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: Iterable[Mapping[str, Any]],
    device: torch.device | str = "cpu",
    *,
    include_metadata: bool = False,
) -> PredictionSet:
    """Esegue il modello su tutto il loader (modalità eval, senza gradienti)."""
    device = torch.device(device)
    model.eval()
    preds, targets, masks, areas = [], [], [], []
    climates, dates, sample_indices, target_days = [], [], [], []
    for batch in loader:
        batch_dev = move_batch_to_device(batch, device)
        batch_dev.pop("forecast_date", None)
        out = model(batch_dev)
        preds.append(out.detach().cpu().numpy().astype(np.float64))
        targets.append(batch["target_raw"].cpu().numpy().astype(np.float64))
        masks.append(batch["target_mask"].cpu().numpy().astype(bool))
        areas.extend(str(a) for a in batch["area"])
        if include_metadata:
            climates.extend(batch["climate"])
            dates.extend(batch.get("forecast_date", [None] * out.shape[0]))
            sample_indices.append(batch["sample_idx"].cpu().numpy())
            target_days.append(batch["future_target_positions"].cpu().numpy() + 1)
    if not preds:
        raise ValueError("Il loader è vuoto: nessuna predizione calcolata.")
    metadata = None
    if include_metadata:
        metadata = ForecastMetadata(climates, dates, np.concatenate(sample_indices), np.concatenate(target_days))
    return PredictionSet(
        preds=np.concatenate(preds, axis=0),
        target_raw=np.concatenate(targets, axis=0),
        target_mask=np.concatenate(masks, axis=0),
        areas=areas,
        metadata=metadata,
    )


def to_original_scale(preds: np.ndarray, scaler: Any | None) -> np.ndarray:
    """Riporta le predizioni `(N, H, C, Q)` sulla scala originale degli indici.

    Con `scaler=None` (target non normalizzati) le predizioni sono già sulla
    scala originale. L'inversa di `standardization_arcsinh` è monotona
    crescente, quindi l'ordine dei quantili resta garantito.
    """
    if scaler is None:
        return np.asarray(preds, dtype=np.float64)
    return np.asarray(scaler.inverse_transform_predictions(np.asarray(preds, dtype=np.float64)), dtype=np.float64)


# =============================================================================
# 2. Scala della MASE (persistenza sul train)
# =============================================================================


def persistence_mae_per_target(target_raw: np.ndarray, target_mask: np.ndarray, last_obs_raw: np.ndarray) -> np.ndarray:
    """MAE della persistenza per indice `(C,)`, media sui 3 step e sui target validi."""
    target_raw = np.asarray(target_raw, dtype=np.float64)
    valid = ~np.asarray(target_mask, dtype=bool)
    naive = np.broadcast_to(np.asarray(last_obs_raw, dtype=np.float64)[:, None, :], target_raw.shape)
    err = np.abs(target_raw - naive)
    scale = np.array(
        [err[..., c][valid[..., c]].mean() if valid[..., c].any() else np.nan for c in range(target_raw.shape[-1])]
    )
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError(f"Scala MASE non valida: {scale}.")
    return scale


def compute_mase_scale_from_train(cfg: Mapping[str, Any], project_root: Path = PROJECT_ROOT) -> np.ndarray:
    """Calcola la scala della MASE sull'intero split di train (scala originale).

    Target e `last_obs` grezzi non dipendono da normalizzazione o feature di
    dominio, quindi carichiamo il train nella forma più leggera possibile.
    """
    from src.dataset import PreprocessingConfig, VegetationDataset

    prep = dataclasses.replace(
        PreprocessingConfig.from_config(cfg),
        normalize_features=False,
        normalize_targets=False,
        drop_features=(),
        mask_wind_zeros=False,
        domain_features=(),
    )
    data_cfg = cfg["data"]
    split_dir = Path(project_root) / data_cfg["root"] / data_cfg["splits"]["train"]
    ds = VegetationDataset(split_dir, scaler=None, preprocessing=prep, verify_json=False)
    # Con normalize_targets=False i buffer interni sono già sulla scala originale.
    return persistence_mae_per_target(ds._target_raw, ds._target_mask, ds._last_obs)


def load_or_compute_mase_scale(
    cfg: Mapping[str, Any],
    cache_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> np.ndarray:
    """Legge la scala MASE dalla cache JSON oppure la calcola e la salva."""
    if cache_path is not None and cache_path.is_file():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return np.asarray([payload["scale"][name] for name in TARGET_SHORT_NAMES], dtype=np.float64)

    scale = compute_mase_scale_from_train(cfg, project_root=project_root)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "description": "MAE della persistenza (last_obs) sull'intero split di train, scala originale, media sui 3 step.",
            "scale": {name: float(v) for name, v in zip(TARGET_SHORT_NAMES, scale)},
        }
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return scale


# =============================================================================
# 3. Report delle metriche per uno split
# =============================================================================


def _per_target_metrics(
    preds: np.ndarray, target: np.ndarray, mask: np.ndarray, mase_scale: np.ndarray | None, quantiles: Sequence[float]
) -> dict[str, dict[str, float]]:
    """Metriche complessive (sui 3 step) separate per indice NDVI / GNDVI / EVI."""
    q = np.asarray(quantiles, dtype=np.float64)
    median = preds[..., int(np.flatnonzero(np.isclose(q, 0.5))[0])]
    out: dict[str, dict[str, float]] = {}
    for c, name in enumerate(TARGET_SHORT_NAMES[: target.shape[-1]]):
        sl = (slice(None), slice(None), slice(c, c + 1))
        p, y, m, med = preds[sl], target[sl], mask[sl], median[sl]
        row = {
            "rmse": rmse(med, y, m),
            "mae": mae(med, y, m),
            "wmape": wmape(med, y, m),
            "pinball": pinball(p, y, q, m),
            "crps": crps(p, y, q, m),
            "coverage_80": coverage(p, y, m),
        }
        if mase_scale is not None:
            row["mase"] = mase(med, y, float(mase_scale[c]), m)
        out[name] = row
    return out


def _to_jsonable(obj: Any) -> Any:
    """Converte ricorsivamente array NumPy e scalari in tipi serializzabili in JSON."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def evaluate_split(
    preds_raw: np.ndarray,
    target_raw: np.ndarray,
    target_mask: np.ndarray,
    areas: Sequence[str] | None = None,
    *,
    mase_scale: np.ndarray | None = None,
    quantiles: Sequence[float] = QUANTILES,
) -> dict[str, Any]:
    """Report completo di uno split, con predizioni già sulla scala originale.

    Struttura del risultato:
        n_samples, n_valid_targets
        overall:    {rmse, mae, wmape, mase, pinball, crps, coverage_80}  (micro-media sulle finestre)
        by_target:  {NDVI: {...}, GNDVI: {...}, EVI: {...}}
        by_horizon_target: {metrica: matrice (3 step, 3 indici)}
        macro_by_area:     {metrica: valore, n_groups}   (solo se `areas` è fornito)
    """
    preds_raw = np.asarray(preds_raw, dtype=np.float64)
    target_raw = np.asarray(target_raw, dtype=np.float64)
    target_mask = np.asarray(target_mask, dtype=bool)

    full = evaluate_predictions(
        preds_raw, target_raw, target_mask,
        quantiles=quantiles, mase_scale=mase_scale,
        group_ids=list(areas) if areas is not None else None,
    )
    point, unc = full["point"], full["uncertainty"]

    overall = {name: point[name]["overall"] for name in point}
    overall.update({k: unc[k] for k in ("pinball", "crps", "coverage_80")})

    by_cell = {name: point[name]["by_horizon_target"] for name in point}
    by_cell.update({
        "pinball": unc["pinball_by_horizon_target"],
        "crps": unc["crps_by_horizon_target"],
        "coverage_80": unc["coverage_80_by_horizon_target"],
    })

    report: dict[str, Any] = {
        "n_samples": int(preds_raw.shape[0]),
        "n_valid_targets": int((~target_mask).sum()),
        "overall": overall,
        "by_target": _per_target_metrics(preds_raw, target_raw, target_mask, mase_scale, quantiles),
        "by_horizon_target": by_cell,
        "horizon_order": [1, 2, 3],
        "target_order": list(TARGET_SHORT_NAMES),
    }
    if "by_group" in full:
        macro = full["by_group"]["macro"]
        report["macro_by_area"] = {**macro["point"], **macro["uncertainty"], "n_groups": macro["n_groups"]}
    return report


def _forecast_season(forecast_date: str | None) -> str:
    if forecast_date is None:
        return "Sconosciuta"
    try:
        month = date.fromisoformat(forecast_date).month
    except ValueError:
        return "Sconosciuta"
    return ("Inverno", "Primavera", "Estate", "Autunno")[month % 12 // 3]


def _mae_by_group(
    median: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    labels: Sequence[str],
) -> dict[str, Any]:
    """MAE per indice, aggregato sui target validi dei tre step di ogni gruppo."""
    groups = np.asarray(labels)
    report = {}
    for label in sorted(set(labels)):
        selected = groups == label
        p, y, m = median[selected], target[selected], mask[selected]
        valid = (~m) & np.isfinite(p) & np.isfinite(y)
        report[label] = {
            "n_samples": int(selected.sum()),
            "by_target": {
                name: {
                    "mae": mae(p[..., c:c + 1], y[..., c:c + 1], m[..., c:c + 1]),
                    "n_valid_targets": int(valid[..., c].sum()),
                }
                for c, name in enumerate(TARGET_SHORT_NAMES)
            },
        }
    return report


# =============================================================================
# 4. Valutazione di uno o più checkpoint
# =============================================================================


def _data_cache_key(cfg: Mapping[str, Any], include_forecast_dates: bool) -> str:
    """Chiave che identifica i dati prodotti da una configurazione (per riusare i DataLoader)."""
    return json.dumps(
        {"data": cfg.get("data"), "preprocessing": cfg.get("preprocessing"), "dates": include_forecast_dates},
        sort_keys=True,
        default=str,
    )


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    splits: Sequence[str] = DEFAULT_EVAL_SPLITS,
    device: str = "auto",
    batch_size: int | None = None,
    mase_scale: np.ndarray | None = None,
    loader_cache: dict[str, dict[str, Any]] | None = None,
    project_root: Path = PROJECT_ROOT,
    verbose: bool = True,
    plots_dir: Path | None = None,
) -> dict[str, Any]:
    """Restituisce il report e salva le figure per split se viene indicata `plots_dir`."""
    from src.dataset import PreprocessingConfig, build_dataloaders
    from src.preprocessing import ArcsinhScaler
    from src.train import load_model_from_checkpoint, resolve_device

    checkpoint_path = Path(checkpoint_path)
    dev = resolve_device(device)
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device=dev)
    cfg = ckpt["config"]
    prep = PreprocessingConfig.from_config(cfg)

    # Stesso scaler (solo train) e stesso preprocessing usati in addestramento.
    needs_scaler = prep.normalize_features or prep.normalize_targets
    scaler = ArcsinhScaler.from_config(cfg, project_root=project_root) if needs_scaler else None
    target_scaler = scaler if prep.normalize_targets else None

    # I DataLoader dipendono solo da dati e preprocessing: li riusiamo tra checkpoint compatibili.
    include_metadata = plots_dir is not None
    key = _data_cache_key(cfg, include_metadata)
    cache = loader_cache.setdefault(key, {}) if loader_cache is not None else {}
    missing = [s for s in splits if s not in cache]
    if missing:
        if verbose:
            print(f"  Caricamento split {missing} ...")
        cache.update(
            build_dataloaders(
                cfg, splits=missing, scaler=scaler, batch_size=batch_size,
                project_root=project_root, include_forecast_dates=include_metadata,
            )
        )

    quantiles = cfg.get("task", {}).get("quantiles", QUANTILES)
    report: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "experiment": checkpoint_path.parent.name,
        "model": cfg["model"]["name"],
        "num_features": int(ckpt["num_features"]),
        "best_epoch": int(ckpt["best_epoch"]),
        "best_val_loss": float(ckpt["best_val_loss"]),
        "mase_scale": {n: float(v) for n, v in zip(TARGET_SHORT_NAMES, mase_scale)} if mase_scale is not None else None,
        "splits": {},
    }
    for split in splits:
        start = time.time()
        pred_set = predict(model, cache[split], dev, include_metadata=include_metadata)
        preds_raw = to_original_scale(pred_set.preds, target_scaler)
        split_report = evaluate_split(
            preds_raw, pred_set.target_raw, pred_set.target_mask, pred_set.areas,
            mase_scale=mase_scale, quantiles=quantiles,
        )
        report["splits"][split] = split_report
        if plots_dir is not None and pred_set.metadata is not None:
            from src.eval_plots import plot_split

            median_idx = int(np.flatnonzero(np.isclose(quantiles, 0.5))[0])
            median = preds_raw[..., median_idx]
            seasons = [_forecast_season(day) for day in pred_set.metadata.dates]
            climates = pred_set.metadata.climates
            if any(climate != "unknown" for climate in climates):
                split_report["by_climate"] = _mae_by_group(
                    median, pred_set.target_raw, pred_set.target_mask, climates,
                )
            else:
                split_report["climate_note"] = "La classe climatica è sconosciuta per il 100% delle finestre."
            split_report["by_season"] = _mae_by_group(
                median, pred_set.target_raw, pred_set.target_mask, seasons,
            )
            plot_split(split, split_report, pred_set, preds_raw, plots_dir / split)
        if verbose:
            o = report["splits"][split]["overall"]
            print(
                f"  {split:6s} | N={len(pred_set):6d} | MAE {o['mae']:.4f} | RMSE {o['rmse']:.4f} | "
                f"CRPS {o['crps']:.4f} | pinball {o['pinball']:.4f} | cov80 {o['coverage_80']:.3f} | "
                f"{time.time() - start:.1f}s"
            )
    return report


def summary_rows(reports: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Righe (esperimento, split, indice) con le metriche principali, per CSV e tabelle."""
    rows: list[dict[str, Any]] = []
    for rep in reports:
        for split, split_rep in rep["splits"].items():
            blocks = [("ALL", split_rep["overall"])] + list(split_rep["by_target"].items())
            for target, metrics in blocks:
                row = {"experiment": rep["experiment"], "model": rep["model"], "split": split, "target": target}
                row.update({m: metrics.get(m) for m in SUMMARY_METRICS})
                rows.append(row)
    return rows


def _fmt(value: Any, digits: int = 4) -> str:
    return "–" if value is None or (isinstance(value, float) and not np.isfinite(value)) else f"{value:.{digits}f}"


def summary_markdown(reports: Sequence[Mapping[str, Any]]) -> str:
    """Tabella markdown con le metriche complessive e le note sui dati per ciascuno split."""
    header = "| Esperimento | Split | RMSE | MAE | WMAPE | MASE | Pinball | CRPS | Copertura 80% |"
    lines = [header, "|" + "---|" * 9]
    notes = []
    for rep in reports:
        for split, split_rep in rep["splits"].items():
            o = split_rep["overall"]
            lines.append(
                f"| `{rep['experiment']}` | `{split}` | {_fmt(o.get('rmse'))} | {_fmt(o.get('mae'))} | "
                f"{_fmt(o.get('wmape'))} | {_fmt(o.get('mase'), 3)} | {_fmt(o.get('pinball'))} | "
                f"{_fmt(o.get('crps'))} | {_fmt(o.get('coverage_80'), 3)} |"
            )
            if note := split_rep.get("climate_note"):
                notes.append(f"- `{rep['experiment']}` / `{split}`. {note}")
    if notes:
        lines.extend(["", *notes])
    return "\n".join(lines) + "\n"


def write_report(report: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_jsonable(report), indent=2), encoding="utf-8")


def write_summary(reports: Sequence[Mapping[str, Any]], output_dir: Path) -> tuple[Path, Path]:
    """Scrive `summary.csv` (per indice) e `summary.md` (complessivo) in `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = summary_rows(reports)
    csv_path = output_dir / "summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["experiment", "model", "split", "target", *SUMMARY_METRICS])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (_to_jsonable(v) if v is not None else "") for k, v in row.items()})
    md_path = output_dir / "summary.md"
    md_path.write_text(summary_markdown(reports), encoding="utf-8")
    return csv_path, md_path


def run_evaluation(
    checkpoints: Sequence[str | Path],
    *,
    splits: Sequence[str] = DEFAULT_EVAL_SPLITS,
    device: str = "auto",
    batch_size: int | None = None,
    summary_dir: str | Path | None = None,
    use_mase: bool = True,
    make_plots: bool = True,
    project_root: Path = PROJECT_ROOT,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Valuta tutti i checkpoint, salva `metrics.json` accanto a ciascuno e la tabella riassuntiva.

    Ogni report finisce in `<cartella del checkpoint>/eval/metrics.json`; il
    riepilogo comparativo in `summary_dir` (default: `runs/eval_summary/`).
    Le figure si trovano in `<cartella del checkpoint>/eval/plots/`.
    """
    from src.config import load_config

    if not checkpoints:
        raise ValueError("Nessun checkpoint da valutare.")
    paths = [Path(c) for c in checkpoints]
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint non trovato: {p}")

    base_cfg = load_config()
    runs_dir = Path(project_root) / base_cfg.get("output", {}).get("dir", "runs")
    mase_scale = None
    if use_mase:
        mase_scale = load_or_compute_mase_scale(base_cfg, runs_dir / MASE_SCALE_FILE, project_root=project_root)
        if verbose:
            pretty = ", ".join(f"{n} {v:.4f}" for n, v in zip(TARGET_SHORT_NAMES, mase_scale))
            print(f"Scala MASE (persistenza sul train): {pretty}")

    loader_cache: dict[str, dict[str, Any]] = {}
    reports = []
    for path in paths:
        if verbose:
            print(f"\nValutazione di {path}")
        eval_dir = path.parent / "eval"
        plots_dir = eval_dir / "plots" if make_plots else None
        rep = evaluate_checkpoint(
            path, splits=splits, device=device, batch_size=batch_size,
            mase_scale=mase_scale, loader_cache=loader_cache, project_root=project_root, verbose=verbose,
            plots_dir=plots_dir,
        )
        write_report(rep, eval_dir / METRICS_FILE)
        if plots_dir is not None:
            from src.eval_plots import plot_training_history
            from src.train import HISTORY_NAME

            plot_training_history(path.parent / HISTORY_NAME, plots_dir / "training_loss.png")
        reports.append(rep)

    out_dir = Path(summary_dir) if summary_dir is not None else runs_dir / "eval_summary"
    csv_path, md_path = write_summary(reports, out_dir)
    if verbose:
        print("\n" + summary_markdown(reports))
        print(f"Report per checkpoint: <cartella checkpoint>/eval/{METRICS_FILE}")
        if make_plots:
            print("Grafici per checkpoint: <cartella checkpoint>/eval/plots/")
        print(f"Riepilogo: {csv_path} e {md_path}")
    return reports
