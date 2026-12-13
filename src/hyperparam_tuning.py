"""Studio sistematico di tuning iperparametri strettamente `val`-only.

Esplora per ciascuna delle 4 famiglie (`gbdt`, `residual_mlp`, `gru_encdec`,
`transformer`) una griglia controllata attorno alla configurazione di default `H0`
(`config.yaml`), con due fasi:

- **Stage A (`screen`)**: valuta `H0_default` e tutti i challenger a `seed=42`
  esclusivamente sullo split interno `val` (metrica primaria: `val_pinball` sulla
  scala originale tramite `src.metrics.metrics`).
- **Stage B (`confirm`)**: per ogni famiglia in cui almeno un challenger batte
  `H0_default` nello screening, conferma il miglior challenger e `H0_default`
  sui seed `42, 43, 44` sullo split `val`, riportando media e deviazione standard.

Vincolo anti-leakage assoluto:
- Il modulo costruisce esclusivamente i DataLoader `("train", "val")` tramite
  `build_dataloaders(cfg, splits=("train", "val"))` una sola volta per esecuzione.
- Nessuno split di test (`id`, `ood_s`, `ood_t`) viene mai aperto o valutato.
- Non modifica `config.yaml`, `checkpoints/ensemble_4arch/` né i checkpoint in
  `runs/*_seed*/`.

Uso:
    python -m src.hyperparam_tuning --families gbdt residual_mlp --stage all
    python -m src.hyperparam_tuning --families gru_encdec --stage all
    python -m src.hyperparam_tuning --families transformer --stage all
    python -m src.hyperparam_tuning --dummy --families gbdt --stage all --confirm-seeds 42 43
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import yaml

from src.config import PROJECT_ROOT, load_config
from src.contract import QUANTILES
from src.dataset import build_dataloaders
from src.eval import (
    evaluate_split,
    predict,
    to_original_scale,
    to_original_scale_targets,
)
from src.train import load_model_from_checkpoint, make_dummy_loaders, resolve_device, train

TUNING_FAMILIES: tuple[str, ...] = ("gbdt", "residual_mlp", "gru_encdec", "transformer")

TUNING_GRID: dict[str, dict[str, dict[str, Any]]] = {
    "gbdt": {
        "H0_default": {},
        "G1_leaves15": {"model.params.gbdt.max_leaf_nodes": 15},
        "G2_leaves63": {"model.params.gbdt.max_leaf_nodes": 63},
        "G3_minleaf100": {"model.params.gbdt.min_samples_leaf": 100},
        "G4_lr003": {"model.params.gbdt.learning_rate": 0.03, "model.params.gbdt.max_iter": 450},
        "G5_l2_5": {"model.params.gbdt.l2_regularization": 5.0},
    },
    "residual_mlp": {
        "H0_default": {},
        "M1_width64": {"model.params.residual_mlp.hidden_dim": 64},
        "M2_width256": {"model.params.residual_mlp.hidden_dim": 256},
        "M3_layers3": {"model.params.residual_mlp.num_layers": 3},
        "M4_drop02": {"model.params.residual_mlp.dropout": 0.2},
        "M5_lr5e4": {"training.learning_rate": 5.0e-4},
    },
    "gru_encdec": {
        "H0_default": {},
        "R1_hid48": {"model.params.gru_encdec.hidden_dim": 48},
        "R2_hid96": {"model.params.gru_encdec.hidden_dim": 96},
        "R3_drop015": {"model.params.gru_encdec.dropout": 0.15},
        "R4_lr5e4": {"training.learning_rate": 5.0e-4},
    },
    "transformer": {
        "H0_default": {},
        "T1_d48": {"model.params.transformer.d_model": 48, "model.params.transformer.dim_feedforward": 144},
        "T2_d96": {"model.params.transformer.d_model": 96, "model.params.transformer.dim_feedforward": 288},
        "T3_drop025": {"model.params.transformer.dropout": 0.25},
        "T4_lr5e4": {"training.learning_rate": 5.0e-4},
    },
}

DEFAULT_OUTPUT_DIR: Path = PROJECT_ROOT / "runs" / "tuning"
DEFAULT_REPORT_DIR: Path = PROJECT_ROOT / "docs" / "figures" / "tuning"

_CSV_FIELDS: tuple[str, ...] = (
    "family",
    "config_id",
    "stage",
    "seed",
    "overrides",
    "reused_baseline",
    "n_params",
    "best_epoch",
    "best_val_loss",
    "train_seconds",
    "val_pinball",
    "val_crps",
    "val_mase",
    "val_mae",
    "val_rmse",
    "val_wmape",
    "val_coverage",
    "val_interval_width",
    "val_crossing_rate",
    "val_macro_area_pinball",
    "val_macro_area_mase",
    "checkpoint_path",
    "status",
)


def apply_overrides(
    base_cfg: Mapping[str, Any],
    family: str,
    seed: int,
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    """Costruisce una copia della configurazione con `model.name`, `seed` e override puntuali."""
    if family not in TUNING_FAMILIES:
        raise ValueError(f"Famiglia non supportata: {family!r}. Disponibili: {TUNING_FAMILIES}.")
    cfg = copy.deepcopy(dict(base_cfg))
    cfg["seed"] = int(seed)
    cfg["model"]["name"] = family
    for dotted_key, value in overrides.items():
        parts = dotted_key.split(".")
        cursor: Any = cfg
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                raise KeyError(f"Chiave di configurazione non valida negli override: {dotted_key!r}")
            cursor = cursor[part]
        cursor[parts[-1]] = copy.deepcopy(value)
    return cfg


def _normalized_family_signature(cfg: Mapping[str, Any], family: str) -> dict[str, Any]:
    """Firma canonica di una configurazione per verificare il riuso esatto di `H0`."""
    tcfg = copy.deepcopy(dict(cfg.get("training") or {}))
    tcfg.pop("device", None)
    model_cfg = cfg.get("model") or {}
    params_all = model_cfg.get("params") or {}
    return {
        "seed": int(cfg.get("seed", 42)),
        "data": copy.deepcopy(cfg.get("data")),
        "preprocessing": copy.deepcopy(cfg.get("preprocessing")),
        "task": copy.deepcopy(cfg.get("task")),
        "model_name": str(model_cfg.get("name", "")).lower(),
        "model_params": copy.deepcopy(params_all.get(family) or {}),
        "training": tcfg,
    }


def _read_history_meta(history_path: Path) -> tuple[int | None, float | None, float | None]:
    if not history_path.is_file():
        return None, None, None
    try:
        payload = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None, None
    best_epoch = payload.get("best_epoch")
    best_val_loss = payload.get("best_val_loss")
    epochs = payload.get("epochs") or []
    train_sec = float(sum(float(e.get("seconds", 0.0)) for e in epochs)) if epochs else None
    return (
        int(best_epoch) if best_epoch is not None else None,
        float(best_val_loss) if best_val_loss is not None else None,
        round(train_sec, 2) if train_sec is not None else None,
    )


def _find_reusable_baseline(
    family: str,
    seed: int,
    expected_cfg: Mapping[str, Any],
    baseline_root: Path | None,
) -> Path | None:
    """Restituisce `runs/<family>_seed<seed>/best.pt` solo se la config coincide esattamente con `H0`."""
    if baseline_root is None:
        return None
    run_dir = baseline_root / f"{family}_seed{seed}"
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.is_file():
        return None

    cfg_path = run_dir / "config_used.yaml"
    candidate_cfg: dict[str, Any] | None = None
    if cfg_path.is_file():
        candidate_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    else:
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            candidate_cfg = ckpt.get("config")
        except (OSError, RuntimeError, ValueError):
            return None

    if not isinstance(candidate_cfg, dict):
        return None

    if _normalized_family_signature(candidate_cfg, family) != _normalized_family_signature(expected_cfg, family):
        return None
    return ckpt_path


@torch.no_grad()
def evaluate_model_on_val(
    model: torch.nn.Module,
    val_loader: Iterable[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Valuta un modello sul solo `val_loader` nella scala originale degli indici."""
    pred_set = predict(model, val_loader, device=device)
    dataset = getattr(val_loader, "dataset", None)
    scaler = getattr(dataset, "scaler", None) if dataset is not None else None
    normalize_targets = bool((cfg.get("preprocessing") or {}).get("normalize_targets", True))
    active_scaler = scaler if normalize_targets else None

    preds_raw = to_original_scale(pred_set.preds, active_scaler)
    last_obs_raw = (
        to_original_scale_targets(pred_set.last_obs, active_scaler)
        if pred_set.last_obs is not None
        else None
    )
    quantiles = tuple(float(q) for q in (cfg.get("task") or {}).get("quantiles", QUANTILES))
    report = evaluate_split(
        preds_raw,
        pred_set.target_raw,
        pred_set.target_mask,
        areas=pred_set.areas,
        naive=last_obs_raw,
        quantiles=quantiles,
    )
    return report


def _count_model_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _to_repo_relative(path: Path | str) -> str:
    """Restituisce un path POSIX relativo a `PROJECT_ROOT` quando possibile."""
    raw = Path(path)
    root = PROJECT_ROOT.resolve()
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        return candidate.relative_to(root).as_posix()
    except ValueError:
        return raw.as_posix()


def _reset_loader_generator(loader: Any, seed: int) -> None:
    """Reimposta il generatore RNG del DataLoader per evitare drift tra run sequenziali."""
    gen = getattr(loader, "generator", None)
    if gen is not None:
        gen.manual_seed(int(seed))
    sampler = getattr(loader, "sampler", None)
    sampler_gen = getattr(sampler, "generator", None)
    if sampler_gen is not None and sampler_gen is not gen:
        sampler_gen.manual_seed(int(seed))


def _build_record(
    *,
    family: str,
    config_id: str,
    stage: str,
    seed: int,
    overrides: Mapping[str, Any],
    reused_baseline: bool,
    n_params: int,
    best_epoch: int,
    best_val_loss: float,
    train_seconds: float | None,
    val_report: Mapping[str, Any],
    checkpoint_path: Path,
) -> dict[str, Any]:
    ov = val_report["overall"]
    macro = val_report.get("macro_by_area") or {}
    return {
        "family": family,
        "config_id": config_id,
        "stage": stage,
        "seed": int(seed),
        "overrides": dict(overrides),
        "reused_baseline": bool(reused_baseline),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "train_seconds": float(train_seconds) if train_seconds is not None else None,
        "val_pinball": float(ov["pinball_loss"]),
        "val_crps": float(ov["crps"]),
        "val_mase": float(ov["mase"]),
        "val_mae": float(ov["mae"]),
        "val_rmse": float(ov["rmse"]),
        "val_wmape": float(ov["wmape"]),
        "val_coverage": float(ov["coverage"]),
        "val_interval_width": float(ov["interval_width"]),
        "val_crossing_rate": float(ov["crossing_rate"]),
        "val_macro_area_pinball": float(macro["pinball_loss"]) if "pinball_loss" in macro else None,
        "val_macro_area_mase": float(macro["mase"]) if "mase" in macro else None,
        "checkpoint_path": _to_repo_relative(checkpoint_path),
        "status": "COMPLETED",
    }


def _load_completed_record(
    metrics_path: Path,
    expected_cfg: Mapping[str, Any],
    family: str,
) -> dict[str, Any] | None:
    if not metrics_path.is_file():
        return None
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if payload.get("status") != "COMPLETED":
        return None
    saved_sig = payload.get("config_signature")
    if saved_sig != _normalized_family_signature(expected_cfg, family):
        return None
    rec = payload.get("record")
    return dict(rec) if isinstance(rec, dict) else None


def _save_completed_record(
    metrics_path: Path,
    record: Mapping[str, Any],
    expected_cfg: Mapping[str, Any],
    family: str,
) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "COMPLETED",
        "config_signature": _normalized_family_signature(expected_cfg, family),
        "record": dict(record),
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_single_config(
    *,
    base_cfg: Mapping[str, Any],
    family: str,
    config_id: str,
    stage: str,
    seed: int,
    overrides: Mapping[str, Any],
    train_loader: Iterable[Mapping[str, Any]],
    val_loader: Iterable[Mapping[str, Any]],
    output_dir: Path,
    baseline_root: Path | None,
    reuse_baseline: bool,
    resume: bool,
    device: str,
    verbose: bool,
) -> dict[str, Any]:
    run_dir = output_dir / family / config_id / f"seed{seed}"
    metrics_path = run_dir / "metrics_val.json"
    cfg = apply_overrides(base_cfg, family, seed, overrides)
    cfg["output"]["dir"] = str(run_dir.parent)
    cfg["output"]["experiment_name"] = run_dir.name

    if resume:
        cached = _load_completed_record(metrics_path, cfg, family)
        if cached is not None:
            if verbose:
                print(
                    f"[resume] {family}/{config_id}/seed{seed} già completato "
                    f"(val_pinball={cached['val_pinball']:.5f})"
                )
            return cached

    reused_ckpt: Path | None = None
    if config_id == "H0_default" and reuse_baseline:
        reused_ckpt = _find_reusable_baseline(family, seed, cfg, baseline_root)

    if reused_ckpt is not None:
        resolved_dev = resolve_device(device)
        model, ckpt = load_model_from_checkpoint(reused_ckpt, device=resolved_dev)
        hist_ep, hist_val, hist_sec = _read_history_meta(reused_ckpt.parent / "history.json")
        best_epoch = hist_ep if hist_ep is not None else int(ckpt.get("best_epoch", 1))
        best_val_loss = hist_val if hist_val is not None else float(ckpt.get("best_val_loss", float("nan")))
        val_report = evaluate_model_on_val(model, val_loader, cfg, device=resolved_dev)
        record = _build_record(
            family=family,
            config_id=config_id,
            stage=stage,
            seed=seed,
            overrides=overrides,
            reused_baseline=True,
            n_params=_count_model_params(model),
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            train_seconds=hist_sec,
            val_report=val_report,
            checkpoint_path=reused_ckpt,
        )
        if verbose:
            print(
                f"[reuse H0] {family}/{config_id}/seed{seed} -> "
                f"val_pinball={record['val_pinball']:.5f}, val_mase={record['val_mase']:.4f}"
            )
    else:
        _reset_loader_generator(train_loader, seed)
        result = train(cfg, train_loader, val_loader, output_dir=run_dir, save=True, verbose=verbose)
        assert result.checkpoint_path is not None
        _, _, hist_sec = _read_history_meta(run_dir / "history.json")
        eval_device = next(result.model.parameters()).device if _count_model_params(result.model) > 0 else "cpu"
        val_report = evaluate_model_on_val(result.model, val_loader, cfg, device=eval_device)
        record = _build_record(
            family=family,
            config_id=config_id,
            stage=stage,
            seed=seed,
            overrides=overrides,
            reused_baseline=False,
            n_params=_count_model_params(result.model),
            best_epoch=result.best_epoch,
            best_val_loss=result.best_val_loss,
            train_seconds=hist_sec,
            val_report=val_report,
            checkpoint_path=result.checkpoint_path,
        )
        if verbose:
            print(
                f"[trained] {family}/{config_id}/seed{seed} -> "
                f"val_pinball={record['val_pinball']:.5f}, val_mase={record['val_mase']:.4f}"
            )

    _save_completed_record(metrics_path, record, cfg, family)
    return record


def _collect_all_records(output_dir: Path, new_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    if output_dir.is_dir():
        for metrics_path in sorted(output_dir.glob("*/*/seed*/metrics_val.json")):
            try:
                payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            rec = payload.get("record")
            if payload.get("status") == "COMPLETED" and isinstance(rec, dict):
                key = (str(rec["family"]), str(rec["config_id"]), int(rec["seed"]))
                by_key[key] = dict(rec)
    for rec in new_records:
        key = (str(rec["family"]), str(rec["config_id"]), int(rec["seed"]))
        by_key[key] = dict(rec)

    fam_order = {f: i for i, f in enumerate(TUNING_FAMILIES)}
    return sorted(
        by_key.values(),
        key=lambda r: (fam_order.get(str(r["family"]), 99), float(r["val_pinball"]), str(r["config_id"]), int(r["seed"])),
    )


def _compute_confirm_summary(records: Sequence[Mapping[str, Any]], confirm_seeds: Sequence[int]) -> list[dict[str, Any]]:
    seeds_set = {int(s) for s in confirm_seeds}
    by_family: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in records:
        if int(r["seed"]) not in seeds_set:
            continue
        fam = str(r["family"])
        cid = str(r["config_id"])
        by_family.setdefault(fam, {}).setdefault(cid, []).append(dict(r))

    rows: list[dict[str, Any]] = []
    for fam in TUNING_FAMILIES:
        fam_configs = by_family.get(fam) or {}
        if not fam_configs:
            continue
        # Considera configurazioni che hanno tutti i `confirm_seeds`
        full_configs = {
            cid: recs
            for cid, recs in fam_configs.items()
            if {int(x["seed"]) for x in recs} >= seeds_set
        }
        if not full_configs:
            continue

        h0_recs = full_configs.get("H0_default")
        h0_pb_mean = float(np.mean([r["val_pinball"] for r in h0_recs])) if h0_recs else float("nan")
        h0_pb_std = float(np.std([r["val_pinball"] for r in h0_recs], ddof=1)) if h0_recs and len(h0_recs) > 1 else 0.0

        for cid, recs in sorted(
            full_configs.items(),
            key=lambda item: float(np.mean([x["val_pinball"] for x in item[1]])),
        ):
            pbs = np.array([float(r["val_pinball"]) for r in recs], dtype=np.float64)
            crpss = np.array([float(r["val_crps"]) for r in recs], dtype=np.float64)
            mases = np.array([float(r["val_mase"]) for r in recs], dtype=np.float64)
            maes = np.array([float(r["val_mae"]) for r in recs], dtype=np.float64)
            rmses = np.array([float(r["val_rmse"]) for r in recs], dtype=np.float64)
            covs = np.array([float(r["val_coverage"]) for r in recs], dtype=np.float64)

            pb_mean = float(np.mean(pbs))
            pb_std = float(np.std(pbs, ddof=1)) if len(pbs) > 1 else 0.0
            delta_vs_h0 = pb_mean - h0_pb_mean if math.isfinite(h0_pb_mean) else float("nan")
            comb_std = math.sqrt(pb_std ** 2 + h0_pb_std ** 2)
            beats_mean = bool(cid != "H0_default" and math.isfinite(delta_vs_h0) and delta_vs_h0 < 0.0)
            beats_1std = bool(cid != "H0_default" and math.isfinite(delta_vs_h0) and delta_vs_h0 < -comb_std)
            rows.append({
                "family": fam,
                "config_id": cid,
                "n_seeds": len(recs),
                "seeds": ",".join(str(s) for s in sorted(seeds_set)),
                "n_params": int(recs[0]["n_params"]),
                "val_pinball_mean": pb_mean,
                "val_pinball_std": pb_std,
                "val_crps_mean": float(np.mean(crpss)),
                "val_crps_std": float(np.std(crpss, ddof=1)) if len(crpss) > 1 else 0.0,
                "val_mase_mean": float(np.mean(mases)),
                "val_mase_std": float(np.std(mases, ddof=1)) if len(mases) > 1 else 0.0,
                "val_mae_mean": float(np.mean(maes)),
                "val_mae_std": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
                "val_rmse_mean": float(np.mean(rmses)),
                "val_rmse_std": float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0,
                "val_coverage_mean": float(np.mean(covs)),
                "val_coverage_std": float(np.std(covs, ddof=1)) if len(covs) > 1 else 0.0,
                "delta_pinball_vs_h0": delta_vs_h0,
                "beats_h0_mean": beats_mean,
                "beats_h0_gt_1std": beats_1std,
            })
    return rows


def _write_reports(
    output_dir: Path,
    report_dir: Path,
    new_records: Sequence[Mapping[str, Any]],
    confirm_seeds: Sequence[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    report_dir.mkdir(parents=True, exist_ok=True)
    all_records = _collect_all_records(output_dir, new_records)
    for rec in all_records:
        if rec.get("checkpoint_path"):
            rec["checkpoint_path"] = _to_repo_relative(rec["checkpoint_path"])

    csv_path = report_dir / "tuning_val.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_CSV_FIELDS))
        writer.writeheader()
        for rec in all_records:
            row = dict(rec)
            row["overrides"] = json.dumps(rec["overrides"], sort_keys=True)
            writer.writerow({k: row.get(k) for k in _CSV_FIELDS})

    confirm_rows = _compute_confirm_summary(all_records, confirm_seeds)
    confirm_csv = report_dir / "tuning_confirm_val.csv"
    confirm_fields = [
        "family",
        "config_id",
        "n_seeds",
        "seeds",
        "n_params",
        "val_pinball_mean",
        "val_pinball_std",
        "val_crps_mean",
        "val_crps_std",
        "val_mase_mean",
        "val_mase_std",
        "val_mae_mean",
        "val_mae_std",
        "val_rmse_mean",
        "val_rmse_std",
        "val_coverage_mean",
        "val_coverage_std",
        "delta_pinball_vs_h0",
        "beats_h0_mean",
        "beats_h0_gt_1std",
    ]
    with confirm_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=confirm_fields)
        writer.writeheader()
        for row in confirm_rows:
            writer.writerow(row)

    json_path = report_dir / "tuning_val.json"
    json_path.write_text(
        json.dumps(
            {
                "protocol": "val_only_strict_no_test_peeking",
                "primary_metric": "val_pinball",
                "confirm_seeds": [int(s) for s in confirm_seeds],
                "records": all_records,
                "confirm_summary": confirm_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return all_records, confirm_rows


def run_tuning(
    cfg: Mapping[str, Any],
    *,
    families: Sequence[str] = TUNING_FAMILIES,
    stage: str = "all",
    screen_seed: int = 42,
    confirm_seeds: Sequence[int] = (42, 43, 44),
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    baseline_root: str | Path | None = PROJECT_ROOT / "runs",
    reuse_baseline: bool = True,
    resume: bool = True,
    dummy: bool = False,
    verbose: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Esegue screening (Stage A) e/o conferma multi-seed (Stage B) solo su `train`/`val`."""
    if stage not in ("screen", "confirm", "all"):
        raise ValueError(f"stage deve essere 'screen', 'confirm' o 'all', trovato {stage!r}.")
    selected_families = tuple(families)
    for fam in selected_families:
        if fam not in TUNING_FAMILIES:
            raise ValueError(f"Famiglia sconosciuta: {fam!r}. Validi: {TUNING_FAMILIES}.")

    out_path = Path(output_dir)
    rep_path = Path(report_dir)
    base_runs_path = None if (dummy or baseline_root is None) else Path(baseline_root)
    eff_reuse = bool(reuse_baseline and not dummy and base_runs_path is not None)

    if dummy:
        dummy_cfg = copy.deepcopy(dict(cfg))
        dummy_cfg["training"]["epochs"] = min(int(dummy_cfg["training"]["epochs"]), 2)
        base_cfg = dummy_cfg
        train_loader, val_loader = make_dummy_loaders(base_cfg, n_train_batches=4, n_val_batches=2, batch_size=16, seed=0)
        device = "cpu"
    else:
        base_cfg = copy.deepcopy(dict(cfg))
        loaders = build_dataloaders(base_cfg, splits=("train", "val"))
        train_loader, val_loader = loaders["train"], loaders["val"]
        device = str(resolve_device(str((base_cfg.get("training") or {}).get("device", "auto"))))

    session_records: list[dict[str, Any]] = []

    for fam in selected_families:
        grid = TUNING_GRID[fam]
        screen_records: dict[str, dict[str, Any]] = {}

        if stage in ("screen", "all"):
            for config_id, overrides in grid.items():
                rec = _run_single_config(
                    base_cfg=base_cfg,
                    family=fam,
                    config_id=config_id,
                    stage="screen",
                    seed=int(screen_seed),
                    overrides=overrides,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    output_dir=out_path,
                    baseline_root=base_runs_path,
                    reuse_baseline=eff_reuse,
                    resume=resume,
                    device=device,
                    verbose=verbose,
                )
                session_records.append(rec)
                screen_records[config_id] = rec
                _write_reports(out_path, rep_path, session_records, confirm_seeds)
        else:
            # Stage == "confirm": legge eventuali risultati di screen già salvati.
            for config_id, overrides in grid.items():
                cand_cfg = apply_overrides(base_cfg, fam, int(screen_seed), overrides)
                cached = _load_completed_record(
                    out_path / fam / config_id / f"seed{int(screen_seed)}" / "metrics_val.json",
                    cand_cfg,
                    fam,
                )
                if cached is not None:
                    screen_records[config_id] = cached

        if stage in ("confirm", "all"):
            h0_rec = screen_records.get("H0_default")
            if h0_rec is None:
                raise RuntimeError(f"Risultato H0_default mancante per {fam} (seed={screen_seed}) prima di confirm.")
            h0_pb = float(h0_rec["val_pinball"])
            challengers = [
                (cid, rec)
                for cid, rec in screen_records.items()
                if cid != "H0_default" and float(rec["val_pinball"]) < h0_pb
            ]
            if not challengers:
                if verbose:
                    print(f"[confirm] {fam}: nessun challenger batte H0_default (val_pinball={h0_pb:.5f}); skip Stage B.")
                continue

            best_cid, best_rec = min(challengers, key=lambda item: float(item[1]["val_pinball"]))
            if verbose:
                print(
                    f"[confirm] {fam}: miglior challenger {best_cid} "
                    f"(val_pinball={best_rec['val_pinball']:.5f} vs H0={h0_pb:.5f}); "
                    f"conferma su seed {list(confirm_seeds)}."
                )

            for cid_to_confirm in ("H0_default", best_cid):
                overrides = grid[cid_to_confirm]
                for s in confirm_seeds:
                    s_int = int(s)
                    if s_int == int(screen_seed) and cid_to_confirm in screen_records:
                        continue
                    rec = _run_single_config(
                        base_cfg=base_cfg,
                        family=fam,
                        config_id=cid_to_confirm,
                        stage="confirm",
                        seed=s_int,
                        overrides=overrides,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        output_dir=out_path,
                        baseline_root=base_runs_path,
                        reuse_baseline=eff_reuse,
                        resume=resume,
                        device=device,
                        verbose=verbose,
                    )
                    session_records.append(rec)
                    _write_reports(out_path, rep_path, session_records, confirm_seeds)

    return _write_reports(out_path, rep_path, session_records, confirm_seeds)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tuning iperparametri strettamente val-only.")
    parser.add_argument(
        "--families",
        nargs="+",
        default=list(TUNING_FAMILIES),
        choices=list(TUNING_FAMILIES),
        help="famiglie di modelli da sottoporre a tuning (default: tutte e 4)",
    )
    parser.add_argument(
        "--stage",
        default="all",
        choices=("screen", "confirm", "all"),
        help="fase da eseguire: screen (seed 42), confirm (multi-seed) o all",
    )
    parser.add_argument("--screen-seed", type=int, default=42, help="seed di screening (default: 42)")
    parser.add_argument(
        "--confirm-seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="seed di conferma multi-seed (default: 42 43 44)",
    )
    parser.add_argument("--config", type=Path, default=None, help="config YAML di base (default: config.yaml)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="cartella dei checkpoint tuning")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR, help="cartella CSV/JSON di riepilogo")
    parser.add_argument("--no-reuse-baseline", action="store_true", help="non riusare runs/<fam>_seed<seed>/best.pt")
    parser.add_argument("--no-resume", action="store_true", help="non saltare run già completati in output-dir")
    parser.add_argument("--dummy", action="store_true", help="usa batch sintetici invece di DATA/")
    parser.add_argument("--quiet", action="store_true", help="riduce l'output su console")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = load_config(args.config) if args.config is not None else load_config()
    all_records, confirm_rows = run_tuning(
        cfg,
        families=args.families,
        stage=args.stage,
        screen_seed=args.screen_seed,
        confirm_seeds=args.confirm_seeds,
        output_dir=args.output_dir,
        report_dir=args.report_dir,
        reuse_baseline=not args.no_reuse_baseline,
        resume=not args.no_resume,
        dummy=args.dummy,
        verbose=not args.quiet,
    )
    print(f"\nCompletati/registrati {len(all_records)} run in {args.report_dir} ({len(confirm_rows)} righe confirm).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
