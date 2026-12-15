"""Pipeline K-Fold geografica per area sulle 31 aree ufficiali (`crop >= 60%`).

Esegue:
1. Partizione geografica K-fold bilanciata per campioni e climi (`make_kfold_splits`),
   con audit anti-leakage (`audit_kfold_splits`) e salvataggio in `kfold_split.json`.
2. Addestramento per ciascuna coppia `(famiglia, fold)` usando esclusivamente i dati di
   training del fold (`domain_stats` incluse), senza alcun accesso ai test set.
3. Raccolta delle predizioni Out-Of-Fold (OOF) su tutte le 55.298 finestre / 31 aree,
   ottimizzazione dei pesi sul simplesso su OOF (`fit_simplex_ensemble_weights`),
   calibrazione CQR per passo (`+cqr`) e per fascia di giorni (`+cqr_days`) su OOF.
4. Valutazione su `oof`, `id`, `ood_s`, `ood_t` ed esportazione opzionale del bundle
   auto-contenuto compatibile con `python main.py test <dataset_path>`.

Esempio:
    python3 -m src.kfold --audit-only
    python3 -m src.kfold --families gbdt residual_mlp --no-plots
    python3 -m src.kfold --eval-only --save-preds --export-bundle checkpoints/ensemble_4arch_kfold5
"""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.optimize import minimize

from src.config import PROJECT_ROOT, load_config
from src.contract import FEATURE_NAMES, N_FUTURE, N_TARGETS, QUANTILES, TARGET_NAMES
from src.cqr_days import DAY_BINS, DAY_CUTOFFS, apply_binned_offsets, fit_binned_offsets
from src.dataset import build_dataloaders
from src.eval import (
    DEFAULT_EVAL_SPLITS,
    METRICS_CQR_DAYS_FILE,
    METRICS_CQR_FILE,
    METRICS_FILE,
    PREDICTIONS_CQR_DAYS_FILE_TEMPLATE,
    PREDICTIONS_CQR_FILE_TEMPLATE,
    ForecastMetadata,
    PredictionSet,
    _build_report_from_predictions,
    _check_ensemble_alignment,
    _predict_checkpoint_splits,
    _save_split_predictions,
    _to_jsonable,
    apply_cqr_offsets,
    combine_ensemble_predictions,
    export_ensemble_bundle,
    fit_cqr_offsets,
    summary_markdown,
    write_report,
    write_summary,
)
from src.preprocessing import AreaInfo, TrainValSplit, collect_area_infos, make_kfold_splits, resolve_train_areas
from src.train import CHECKPOINT_NAME, train

DEFAULT_FAMILIES: tuple[str, ...] = ("residual_mlp", "gru_encdec", "transformer", "gbdt")
DEFAULT_N_FOLDS: int = 5
DEFAULT_OUTPUT_DIR: Path = Path("runs") / "kfold_5"
SPLIT_AUDIT_FILE = "kfold_split.json"
KFOLD_RESULTS_FILE = "kfold_results.json"


# =============================================================================
# 1. Configurazione fold e audit anti-leakage
# =============================================================================


def build_fold_config(
    base_cfg: Mapping[str, Any],
    family: str,
    fold: int,
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Costruisce la configurazione isolata per la coppia `(family, fold)`."""
    cfg = copy.deepcopy(dict(base_cfg))
    base_seed = int(cfg.get("seed", 42))
    cfg["seed"] = base_seed + int(fold)
    cfg["model"]["name"] = str(family)
    cfg["data"]["val_n_folds"] = int(n_folds)
    cfg["data"]["val_fold"] = int(fold)
    cfg["output"]["dir"] = str(output_dir)
    cfg["output"]["experiment_name"] = f"{family}_fold{int(fold)}"
    return cfg


def audit_kfold_splits(
    splits: Sequence[TrainValSplit],
    expected_areas: Sequence[str] | None = None,
    area_infos: Sequence[AreaInfo] | None = None,
) -> dict[str, Any]:
    """Verifica tutte le invarianti anti-leakage della partizione K-fold."""
    if len(splits) < 2:
        raise ValueError(f"Servono almeno 2 fold per l'audit, trovati {len(splits)}.")

    all_areas_ref = set(splits[0].train_areas) | set(splits[0].val_areas)
    if expected_areas is not None and all_areas_ref != set(expected_areas):
        raise ValueError(
            f"Le aree nei fold ({sorted(all_areas_ref)}) non coincidono con quelle attese ({sorted(expected_areas)})."
        )

    total_expected = splits[0].total_samples
    seen_val_areas: set[str] = set()
    total_val_samples = 0

    all_climates: set[str] = set()
    val_folds_with_climate: dict[str, int] = {}
    for s in splits:
        all_climates.update(s.train_climate_counts)
        all_climates.update(s.val_climate_counts)

    # Verifica disgiunzione e copertura esatta di aree e campioni
    fold_records: list[dict[str, Any]] = []
    for idx, sp in enumerate(splits):
        if sp.mode != "area":
            raise ValueError(f"Fold {idx}: attesa modalità 'area', trovata {sp.mode!r}.")
        tr_set = set(sp.train_areas)
        va_set = set(sp.val_areas)
        if tr_set & va_set:
            raise ValueError(f"Leakage nel fold {idx}: aree condivise {sorted(tr_set & va_set)}.")
        if (tr_set | va_set) != all_areas_ref:
            raise ValueError(f"Fold {idx}: l'unione train|val non copre tutte le aree.")
        if sp.total_samples != total_expected:
            raise ValueError(
                f"Fold {idx}: totale campioni {sp.total_samples} != atteso {total_expected}."
            )
        overlap_prev = seen_val_areas & va_set
        if overlap_prev:
            raise ValueError(f"Fold {idx}: aree di validazione duplicate tra fold: {sorted(overlap_prev)}.")
        seen_val_areas.update(va_set)
        total_val_samples += sp.n_val

        for c in sp.val_climate_counts:
            val_folds_with_climate[c] = val_folds_with_climate.get(c, 0) + 1

        fold_records.append(
            {
                "fold": idx,
                "n_train_areas": len(sp.train_areas),
                "n_val_areas": len(sp.val_areas),
                "n_train": sp.n_train,
                "n_val": sp.n_val,
                "val_fraction": round(sp.val_fraction_actual, 4),
                "val_areas": list(sp.val_areas),
                "train_climate_counts": dict(sp.train_climate_counts),
                "val_climate_counts": dict(sp.val_climate_counts),
            }
        )

    if seen_val_areas != all_areas_ref:
        missing = sorted(all_areas_ref - seen_val_areas)
        raise ValueError(f"Aree mancanti dalla copertura OOF: {missing}.")
    if total_val_samples != total_expected:
        raise ValueError(
            f"Somma campioni OOF ({total_val_samples}) != totale campioni train ({total_expected})."
        )

    if area_infos is not None:
        areas_per_clim: dict[str, int] = {}
        for info in area_infos:
            if info.area not in all_areas_ref:
                continue
            for c, cnt in info.climate_counts.items():
                if cnt > 0:
                    areas_per_clim[c] = areas_per_clim.get(c, 0) + 1
        multi_area_climates = [c for c in sorted(all_climates) if areas_per_clim.get(c, 0) >= 2]
    else:
        multi_area_climates = [c for c in sorted(all_climates) if val_folds_with_climate.get(c, 0) >= 2]

    if splits[0].balance_climate:
        for idx, sp in enumerate(splits):
            for c in multi_area_climates:
                if sp.train_climate_counts.get(c, 0) <= 0:
                    raise ValueError(
                        f"Fold {idx}: la classe climatica multi-area '{c}' è assente dal train."
                    )

    return {
        "status": "PASS",
        "n_folds": len(splits),
        "n_areas": len(all_areas_ref),
        "total_samples": total_expected,
        "total_oof_samples": total_val_samples,
        "multi_area_climates_verified": multi_area_climates,
        "folds": fold_records,
    }


def write_kfold_audit(
    splits: Sequence[TrainValSplit],
    output_dir: Path,
    *,
    expected_areas: Sequence[str] | None = None,
    area_infos: Sequence[AreaInfo] | None = None,
) -> dict[str, Any]:
    """Esegue l'audit e salva `kfold_split.json` in `output_dir`."""
    audit = audit_kfold_splits(splits, expected_areas=expected_areas, area_infos=area_infos)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / SPLIT_AUDIT_FILE).write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


# =============================================================================
# 2. Training con resume sicuro
# =============================================================================


def _checkpoint_matches_fold(
    ckpt_path: Path,
    fold_cfg: Mapping[str, Any],
    family: str,
    fold: int,
    n_folds: int,
) -> bool:
    """True se `ckpt_path` corrisponde esattamente a configurazione, fold e seed attesi."""
    if not ckpt_path.is_file():
        return False
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        return False
    cfg = ckpt.get("config") or {}
    data_cfg = cfg.get("data") or {}
    model_cfg = cfg.get("model") or {}
    if model_cfg.get("name") != family:
        return False
    if data_cfg.get("val_n_folds") != int(n_folds) or data_cfg.get("val_fold") != int(fold):
        return False
    if int(ckpt.get("seed", -1)) != int(fold_cfg["seed"]):
        return False
    if data_cfg.get("val_split_seed") != fold_cfg["data"].get("val_split_seed"):
        return False
    if data_cfg.get("train_areas_file") != fold_cfg["data"].get("train_areas_file"):
        return False
    if cfg.get("preprocessing") != fold_cfg.get("preprocessing"):
        return False
    if (model_cfg.get("params") or {}).get(family) != (fold_cfg["model"].get("params") or {}).get(family):
        return False
    if cfg.get("training") != fold_cfg.get("training"):
        return False
    return True


def train_kfold_models(
    base_cfg: Mapping[str, Any],
    *,
    families: Sequence[str] = DEFAULT_FAMILIES,
    n_folds: int = DEFAULT_N_FOLDS,
    folds: Sequence[int] | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    resume: bool = True,
    project_root: Path = PROJECT_ROOT,
    verbose: bool = True,
) -> dict[tuple[str, int], Path]:
    """Addestra tutte le coppie `(family, fold)` richieste con resume sicuro."""
    fold_indices = list(range(n_folds)) if folds is None else [int(f) for f in folds]
    for f in fold_indices:
        if f < 0 or f >= n_folds:
            raise ValueError(f"Indice fold fuori range [0, {n_folds - 1}]: {f}.")

    checkpoints: dict[tuple[str, int], Path] = {}
    for family in families:
        for fold in fold_indices:
            fold_cfg = build_fold_config(
                base_cfg,
                family,
                fold,
                n_folds=n_folds,
                output_dir=output_dir,
            )
            fold_dir = Path(output_dir) / f"{family}_fold{fold}"
            ckpt_path = fold_dir / CHECKPOINT_NAME
            if resume and _checkpoint_matches_fold(ckpt_path, fold_cfg, family, fold, n_folds):
                if verbose:
                    print(f"[reuse] {family}_fold{fold}: {ckpt_path}")
                checkpoints[(family, fold)] = ckpt_path
                continue

            if verbose:
                print(
                    f"\n=== Training {family} | fold {fold}/{n_folds - 1} "
                    f"(seed={fold_cfg['seed']}) ===",
                    flush=True,
                )
            loaders = build_dataloaders(fold_cfg, splits=("train", "val"), project_root=project_root)
            result = train(
                fold_cfg,
                loaders["train"],
                loaders["val"],
                output_dir=fold_dir,
                save=True,
                verbose=verbose,
            )
            if result.checkpoint_path is None or not result.checkpoint_path.is_file():
                raise RuntimeError(f"Checkpoint non generato per {family}_fold{fold}.")
            checkpoints[(family, fold)] = result.checkpoint_path
    return checkpoints


# =============================================================================
# 3. Raccolta Out-Of-Fold (OOF) e ottimizzazione pesi sul simplesso
# =============================================================================


def _concat_prediction_sets(parts: Sequence[PredictionSet]) -> PredictionSet:
    """Concatena più `PredictionSet` di fold disgiunti in un unico set OOF."""
    if not parts:
        raise ValueError("Nessun PredictionSet da concatenare.")
    preds = np.concatenate([p.preds for p in parts], axis=0)
    target_raw = np.concatenate([p.target_raw for p in parts], axis=0)
    target_mask = np.concatenate([p.target_mask for p in parts], axis=0)
    areas = [a for p in parts for a in p.areas]
    climates = [c for p in parts for c in p.climates] if all(p.climates is not None for p in parts) else None
    sample_idx = (
        np.concatenate([p.sample_idx for p in parts if p.sample_idx is not None], axis=0)
        if all(p.sample_idx is not None for p in parts)
        else None
    )
    last_obs = (
        np.concatenate([p.last_obs for p in parts if p.last_obs is not None], axis=0)
        if all(p.last_obs is not None for p in parts)
        else None
    )
    target_delta_t = (
        np.concatenate([p.target_delta_t for p in parts if p.target_delta_t is not None], axis=0)
        if all(p.target_delta_t is not None for p in parts)
        else None
    )

    metadata = None
    if all(p.metadata is not None for p in parts):
        meta_parts = [p.metadata for p in parts if p.metadata is not None]
        metadata = ForecastMetadata(
            climates=[c for m in meta_parts for c in m.climates],
            dates=[d for m in meta_parts for d in m.dates],
            sample_indices=np.concatenate([m.sample_indices for m in meta_parts], axis=0),
            target_days=np.concatenate([m.target_days for m in meta_parts], axis=0),
        )

    return PredictionSet(
        preds=preds,
        target_raw=target_raw,
        target_mask=target_mask,
        areas=areas,
        climates=climates,
        sample_idx=sample_idx,
        last_obs=last_obs,
        target_delta_t=target_delta_t,
        metadata=metadata,
    )


def _mean_pinball_across_vis(
    preds_raw: np.ndarray,
    target_raw: np.ndarray,
    target_mask: np.ndarray,
    quantiles: Sequence[float] = QUANTILES,
    threshold: float = 1.0,
) -> float:
    """Pinball Loss media sui quantili e mediata uniformemente sui 3 indici (scala originale)."""
    q = np.asarray(quantiles, dtype=np.float64)[None, :]
    vi_losses: list[float] = []
    for c in range(target_raw.shape[-1]):
        y_c = target_raw[:, :, c]
        m_c = target_mask[:, :, c]
        valid = (~m_c) & np.isfinite(y_c) & (np.abs(y_c) <= threshold)
        if not np.any(valid):
            continue
        y_v = y_c[valid].astype(np.float64)[:, None]
        p_v = preds_raw[:, :, c, :][valid].astype(np.float64)
        d = y_v - p_v
        rho = np.abs(d) * (q * (d >= 0) + (1.0 - q) * (d < 0))
        vi_losses.append(float(rho.mean()))
    if not vi_losses:
        raise ValueError("Nessun target valido per calcolare la Pinball Loss.")
    return float(np.mean(vi_losses))


def fit_simplex_ensemble_weights(
    oof_preds_by_family: Mapping[str, np.ndarray],
    target_raw: np.ndarray,
    target_mask: np.ndarray,
    *,
    quantiles: Sequence[float] = QUANTILES,
    threshold: float = 1.0,
    n_random_starts: int = 8,
    seed: int = 42,
) -> dict[str, float]:
    """Trova i pesi ottimali sul simplesso (`w >= 0, sum w = 1`) minimizzando la Pinball OOF."""
    families = list(oof_preds_by_family.keys())
    m = len(families)
    if m == 0:
        raise ValueError("Nessuna famiglia fornita per l'ottimizzazione dei pesi.")
    if m == 1:
        return {families[0]: 1.0}

    q = np.asarray(quantiles, dtype=np.float64)[None, :]
    preds_stack = [np.asarray(oof_preds_by_family[f], dtype=np.float64) for f in families]

    # Pre-estrae le fette valide per ciascun indice (evita allocazioni ripetute durante SLSQP).
    vi_slices: list[tuple[np.ndarray, np.ndarray]] = []
    for c in range(target_raw.shape[-1]):
        y_c = target_raw[:, :, c]
        m_c = target_mask[:, :, c]
        valid = (~m_c) & np.isfinite(y_c) & (np.abs(y_c) <= threshold)
        if not np.any(valid):
            continue
        y_v = y_c[valid].astype(np.float64)[:, None]  # (N_c, 1)
        p_c = np.stack([p[:, :, c, :][valid] for p in preds_stack], axis=0)  # (M, N_c, Q)
        vi_slices.append((p_c, y_v))

    if not vi_slices:
        raise ValueError("Nessun target valido per ottimizzare i pesi dell'ensemble.")

    def _loss(w_raw: np.ndarray) -> float:
        w = np.maximum(w_raw, 0.0)
        s = float(w.sum())
        if s <= 0.0:
            return 1e9
        w = w / s
        total = 0.0
        for p_c, y_v in vi_slices:
            # tensordot: (M,) . (M, N_c, Q) -> (N_c, Q)
            blend = np.tensordot(w, p_c, axes=(0, 0))
            d = y_v - blend
            rho = np.abs(d) * (q * (d >= 0) + (1.0 - q) * (d < 0))
            total += float(rho.mean())
        return total / float(len(vi_slices))

    w_uniform = np.full(m, 1.0 / float(m), dtype=np.float64)
    best_w = w_uniform.copy()
    best_loss = _loss(best_w)

    bounds = [(0.0, 1.0)] * m
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)

    starts: list[np.ndarray] = [w_uniform]
    for i in range(m):
        e = np.zeros(m, dtype=np.float64)
        e[i] = 1.0
        starts.append(e)
    rng = np.random.default_rng(seed)
    for _ in range(max(0, n_random_starts)):
        starts.append(rng.dirichlet(np.ones(m, dtype=np.float64)))

    for x0 in starts:
        res = minimize(
            _loss,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 200},
        )
        cand = np.maximum(np.asarray(res.x, dtype=np.float64), 0.0)
        if float(cand.sum()) <= 0.0:
            continue
        cand /= float(cand.sum())
        cand_loss = _loss(cand)
        if cand_loss < best_loss:
            best_loss = cand_loss
            best_w = cand

    return {fam: float(w) for fam, w in zip(families, best_w)}


# =============================================================================
# 4. Valutazione completa K-Fold, calibrazione OOF ed export bundle
# =============================================================================


def evaluate_kfold_ensemble(
    base_cfg: Mapping[str, Any],
    splits_meta: Sequence[TrainValSplit],
    *,
    families: Sequence[str] = DEFAULT_FAMILIES,
    n_folds: int = DEFAULT_N_FOLDS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    test_splits: Sequence[str] = DEFAULT_EVAL_SPLITS,
    device: str = "auto",
    batch_size: int | None = None,
    save_preds: bool = False,
    make_plots: bool = True,
    export_bundle_dir: Path | None = None,
    bundle_cqr_mode: str = "per_step",
    project_root: Path = PROJECT_ROOT,
    verbose: bool = True,
) -> dict[str, Any]:
    """Valuta tutte le famiglie su OOF + test, ottimizza pesi e CQR su OOF, ed esporta il bundle."""
    eval_splits = tuple(sp for sp in test_splits if sp not in ("train", "val", "oof"))
    loader_cache: dict[str, dict[str, Any]] = {}

    expected_oof_n = sum(sp.n_val for sp in splits_meta)
    oof_pred_sets: dict[str, PredictionSet] = {}
    oof_preds_raw: dict[str, np.ndarray] = {}
    oof_last_obs: dict[str, np.ndarray | None] = {}

    # Per ogni famiglia: predizioni OOF + predizioni di ciascun fold sugli split di test
    family_test_preds: dict[str, dict[str, np.ndarray]] = {}
    ref_test_sets: dict[str, PredictionSet] | None = None
    ref_test_last_obs: dict[str, np.ndarray | None] | None = None
    ref_quantiles: list[float] | None = None
    all_ckpt_paths: list[Path] = []
    ckpt_by_key: dict[tuple[str, int], Path] = {}

    for family in families:
        fold_oof_sets: list[PredictionSet] = []
        fold_oof_preds: list[np.ndarray] = []
        fold_oof_last: list[np.ndarray] = []
        fold_test_pred_lists: dict[str, list[np.ndarray]] = {sp: [] for sp in eval_splits}

        for fold in range(n_folds):
            ckpt_path = Path(output_dir) / f"{family}_fold{fold}" / CHECKPOINT_NAME
            if not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"Checkpoint mancante per la valutazione K-Fold: {ckpt_path}."
                )
            all_ckpt_paths.append(ckpt_path)
            ckpt_by_key[(family, fold)] = ckpt_path

            needed = ("val", *eval_splits)
            if verbose:
                print(f"[eval] Caricamento e inferenza {family}_fold{fold} ...", flush=True)
            meta, pred_sets, preds_raw, last_obs_raw = _predict_checkpoint_splits(
                ckpt_path,
                splits=needed,
                device=device,
                batch_size=batch_size,
                loader_cache=loader_cache,
                project_root=project_root,
                verbose=False,
                include_metadata=True,
                base_cfg=base_cfg,
            )
            if ref_quantiles is None:
                ref_quantiles = list(meta["quantiles"])

            fold_oof_sets.append(pred_sets["val"])
            fold_oof_preds.append(preds_raw["val"])
            lo_val = last_obs_raw["val"]
            if lo_val is not None:
                fold_oof_last.append(lo_val)

            if eval_splits:
                if ref_test_sets is None:
                    ref_test_sets = {sp: pred_sets[sp] for sp in eval_splits}
                    ref_test_last_obs = {sp: last_obs_raw[sp] for sp in eval_splits}
                else:
                    _check_ensemble_alignment(
                        [ref_test_sets, pred_sets],
                        eval_splits,
                    )
                for sp in eval_splits:
                    fold_test_pred_lists[sp].append(preds_raw[sp])

        # Assemblaggio e verifica integrità OOF per famiglia
        cat_set = _concat_prediction_sets(fold_oof_sets)
        if cat_set.sample_idx is not None:
            if len(set(cat_set.sample_idx.tolist())) != len(cat_set.sample_idx):
                raise ValueError(f"Indici campione duplicati nelle predizioni OOF di {family}.")
        if len(cat_set) != expected_oof_n:
            raise ValueError(
                f"Campioni OOF di {family} ({len(cat_set)}) != attesi ({expected_oof_n})."
            )
        oof_pred_sets[family] = cat_set
        oof_preds_raw[family] = np.concatenate(fold_oof_preds, axis=0)
        oof_last_obs[family] = np.concatenate(fold_oof_last, axis=0) if len(fold_oof_last) == n_folds else None

        family_test_preds[family] = {
            sp: combine_ensemble_predictions(fold_test_pred_lists[sp]) if n_folds > 1 else fold_test_pred_lists[sp][0]
            for sp in eval_splits
        }

    # Verifica allineamento OOF tra famiglie diverse
    ref_fam = families[0]
    ref_oof_set = oof_pred_sets[ref_fam]
    for fam in families[1:]:
        cur = oof_pred_sets[fam]
        if cur.target_raw.shape != ref_oof_set.target_raw.shape or not np.allclose(
            cur.target_raw, ref_oof_set.target_raw, atol=1e-6
        ):
            raise ValueError(f"target_raw OOF incoerente tra {ref_fam} e {fam}.")
        if not np.array_equal(cur.target_mask, ref_oof_set.target_mask):
            raise ValueError(f"target_mask OOF incoerente tra {ref_fam} e {fam}.")
        if cur.areas != ref_oof_set.areas:
            raise ValueError(f"areas OOF incoerenti tra {ref_fam} e {fam}.")
        if (
            cur.sample_idx is not None
            and ref_oof_set.sample_idx is not None
            and not np.array_equal(cur.sample_idx, ref_oof_set.sample_idx)
        ):
            raise ValueError(f"sample_idx OOF incoerente tra {ref_fam} e {fam}.")

    assert ref_quantiles is not None
    quantiles = ref_quantiles
    alpha = 1.0 - (float(quantiles[-1]) - float(quantiles[0]))

    all_splits_eval = ("oof", *eval_splits)
    combined_sets: dict[str, PredictionSet] = {"oof": ref_oof_set}
    combined_last_obs: dict[str, np.ndarray | None] = {"oof": oof_last_obs[ref_fam]}
    if ref_test_sets is not None and ref_test_last_obs is not None:
        combined_sets.update(ref_test_sets)
        combined_last_obs.update(ref_test_last_obs)

    oof_days = (
        ref_oof_set.metadata.target_days.astype(np.float64)
        if ref_oof_set.metadata is not None and np.any(ref_oof_set.metadata.target_days > 0)
        else np.asarray(ref_oof_set.target_delta_t, dtype=np.float64)
    )
    days_by_split: dict[str, np.ndarray] = {"oof": oof_days}
    for sp in eval_splits:
        ps = combined_sets[sp]
        days_by_split[sp] = (
            ps.metadata.target_days.astype(np.float64)
            if ps.metadata is not None and np.any(ps.metadata.target_days > 0)
            else np.asarray(ps.target_delta_t, dtype=np.float64)
        )

    # Ottimizzazione pesi sul simplesso su OOF (zero test-set peeking)
    family_weights = fit_simplex_ensemble_weights(
        oof_preds_raw,
        ref_oof_set.target_raw,
        ref_oof_set.target_mask,
        quantiles=quantiles,
    )
    if verbose:
        w_str = ", ".join(f"{f}={w:.4f}" for f, w in family_weights.items())
        print(f"\n[OOF simplex weights] {w_str}")

    reports: list[dict[str, Any]] = []

    def _evaluate_and_save(
        exp_name: str,
        preds_map: Mapping[str, np.ndarray],
        *,
        extra_fields: Mapping[str, Any] | None = None,
        calibrate_on_oof: bool = False,
    ) -> dict[str, Any]:
        exp_dir = Path(output_dir) / exp_name
        meta = {
            "checkpoint": None,
            "experiment": exp_name,
            "model": "kfold_ensemble" if "ensemble" in exp_name else exp_name,
            "num_features": None,
            "best_epoch": None,
            "best_val_loss": None,
            "quantiles": quantiles,
        }
        plots_dir = exp_dir / "plots" if make_plots else None
        if verbose:
            print(f"\n--- {exp_name} ---")
        rep = _build_report_from_predictions(
            meta,
            preds_map,
            combined_sets,
            all_splits_eval,
            last_obs_by_split=combined_last_obs,
            extra_fields=extra_fields,
            verbose=verbose,
            plots_dir=plots_dir,
        )
        write_report(rep, exp_dir / METRICS_FILE)
        if save_preds:
            _save_split_predictions(exp_dir, all_splits_eval, preds_map, combined_sets, combined_last_obs)
        reports.append(rep)

        if not calibrate_on_oof:
            return {"raw": rep}

        # 1. CQR per passo stimata solo su OOF
        cqr_offsets = fit_cqr_offsets(
            preds_map["oof"],
            ref_oof_set.target_raw,
            ref_oof_set.target_mask,
            quantiles=quantiles,
        )
        cqr_preds = {sp: apply_cqr_offsets(preds_map[sp], cqr_offsets) for sp in all_splits_eval}
        if verbose:
            print(f"--- {exp_name}+cqr ---")
        rep_cqr = _build_report_from_predictions(
            meta,
            cqr_preds,
            combined_sets,
            all_splits_eval,
            last_obs_by_split=combined_last_obs,
            experiment_name=f"{exp_name}+cqr",
            extra_fields={**(extra_fields or {}), "cqr_mode": "oof_per_step", "cqr_offsets": cqr_offsets},
            verbose=verbose,
            plots_dir=(exp_dir / "plots_cqr" if make_plots else None),
        )
        write_report(rep_cqr, exp_dir / METRICS_CQR_FILE)
        if save_preds:
            _save_split_predictions(
                exp_dir,
                all_splits_eval,
                cqr_preds,
                combined_sets,
                combined_last_obs,
                template=PREDICTIONS_CQR_FILE_TEMPLATE,
            )
        reports.append(rep_cqr)

        # 2. CQR per fascia di giorni effettivi stimata solo su OOF
        day_offsets = fit_binned_offsets(
            preds_map["oof"],
            ref_oof_set.target_raw,
            ref_oof_set.target_mask,
            days_by_split["oof"],
            alpha=alpha,
            allow_shrink=False,
        )
        days_preds = {
            sp: apply_binned_offsets(preds_map[sp], days_by_split[sp], day_offsets)
            for sp in all_splits_eval
        }
        if verbose:
            print(f"--- {exp_name}+cqr_days ---")
        rep_days = _build_report_from_predictions(
            meta,
            days_preds,
            combined_sets,
            all_splits_eval,
            last_obs_by_split=combined_last_obs,
            experiment_name=f"{exp_name}+cqr_days",
            extra_fields={
                **(extra_fields or {}),
                "cqr_mode": "oof_by_days",
                "cqr_day_cutoffs": list(DAY_CUTOFFS),
                "cqr_day_bins": list(DAY_BINS),
                "cqr_offsets": day_offsets,
            },
            verbose=verbose,
            plots_dir=(exp_dir / "plots_cqr_days" if make_plots else None),
        )
        write_report(rep_days, exp_dir / METRICS_CQR_DAYS_FILE)
        if save_preds:
            _save_split_predictions(
                exp_dir,
                all_splits_eval,
                days_preds,
                combined_sets,
                combined_last_obs,
                template=PREDICTIONS_CQR_DAYS_FILE_TEMPLATE,
            )
        reports.append(rep_days)

        return {
            "raw": rep,
            "cqr": rep_cqr,
            "cqr_days": rep_days,
            "cqr_offsets": cqr_offsets,
            "cqr_day_offsets": day_offsets,
        }

    # Valutazione singole famiglie K-fold (con CQR OOF per confronto trasparente)
    for fam in families:
        fam_preds = {"oof": oof_preds_raw[fam], **family_test_preds[fam]}
        _evaluate_and_save(
            f"{fam}_kfold{n_folds}",
            fam_preds,
            extra_fields={"family": fam, "n_folds": n_folds},
            calibrate_on_oof=True,
        )

    summary_payload: dict[str, Any] = {
        "n_folds": n_folds,
        "families": list(families),
        "family_weights_oof": family_weights,
        "members": [str(p) for p in all_ckpt_paths],
    }

    if len(families) >= 2:
        # Ensemble uniforme (1 / M_families per famiglia, 1 / (M_families * K) per modello)
        uniform_weights = [1.0 / float(len(families))] * len(families)
        ens_uniform_preds = {
            "oof": combine_ensemble_predictions([oof_preds_raw[f] for f in families], weights=uniform_weights),
            **{
                sp: combine_ensemble_predictions(
                    [family_test_preds[f][sp] for f in families], weights=uniform_weights
                )
                for sp in eval_splits
            },
        }
        ens_u_name = f"ensemble_{len(families)}arch_kfold{n_folds}_uniform"
        res_u = _evaluate_and_save(
            ens_u_name,
            ens_uniform_preds,
            extra_fields={"family_weights": {f: 1.0 / len(families) for f in families}},
            calibrate_on_oof=True,
        )

        # Ensemble pesato via simplesso su OOF
        opt_w_list = [family_weights[f] for f in families]
        ens_weighted_preds = {
            "oof": combine_ensemble_predictions([oof_preds_raw[f] for f in families], weights=opt_w_list),
            **{
                sp: combine_ensemble_predictions(
                    [family_test_preds[f][sp] for f in families], weights=opt_w_list
                )
                for sp in eval_splits
            },
        }
        ens_w_name = f"ensemble_{len(families)}arch_kfold{n_folds}_weighted"
        res_w = _evaluate_and_save(
            ens_w_name,
            ens_weighted_preds,
            extra_fields={"family_weights": family_weights},
            calibrate_on_oof=True,
        )

        summary_payload["uniform_ensemble"] = ens_u_name
        summary_payload["weighted_ensemble"] = ens_w_name
        summary_payload["uniform_cqr_offsets"] = res_u["cqr_offsets"]
        summary_payload["uniform_cqr_day_offsets"] = res_u["cqr_day_offsets"]
        summary_payload["weighted_cqr_offsets"] = res_w["cqr_offsets"]
        summary_payload["weighted_cqr_day_offsets"] = res_w["cqr_day_offsets"]

        if export_bundle_dir is not None:
            # Sceglie tra pesi uniformi vs pesati ESCLUSIVAMENTE su OOF; la CQR del bundle usa
            # di default la modalità standard `per_step` (`by_days` resta esplorativa o selezionabile).
            u_oof_pin = res_u["raw"]["splits"]["oof"]["overall"]["pinball_loss"]
            w_oof_pin = res_w["raw"]["splits"]["oof"]["overall"]["pinball_loss"]
            use_weighted = w_oof_pin <= u_oof_pin
            chosen_res = res_w if use_weighted else res_u
            chosen_fam_w = family_weights if use_weighted else {f: 1.0 / len(families) for f in families}
            chosen_name = ens_w_name if use_weighted else ens_u_name

            if bundle_cqr_mode == "auto":
                cqr_step_crps = chosen_res["cqr"]["splits"]["oof"]["overall"]["crps"]
                cqr_days_crps = chosen_res["cqr_days"]["splits"]["oof"]["overall"]["crps"]
                chosen_mode = "by_days" if cqr_days_crps < cqr_step_crps else "per_step"
            elif bundle_cqr_mode in ("per_step", "by_days"):
                chosen_mode = bundle_cqr_mode
            else:
                raise ValueError(f"bundle_cqr_mode non valido: {bundle_cqr_mode!r}.")
            chosen_offsets = (
                chosen_res["cqr_day_offsets"] if chosen_mode == "by_days" else chosen_res["cqr_offsets"]
            )

            member_weights = [chosen_fam_w[fam] / float(n_folds) for fam in families for _ in range(n_folds)]
            scaler_path = Path(project_root) / base_cfg["data"]["root"] / base_cfg["data"]["scaler_file"]
            export_ensemble_bundle(
                all_ckpt_paths,
                scaler_path,
                chosen_offsets,
                export_bundle_dir,
                ensemble_name=chosen_name,
                quantiles=quantiles,
                cqr_calibration_note=(
                    f"OOF {n_folds}-fold simplex weights and CQR ({chosen_mode}) fitted exclusively "
                    f"on all {expected_oof_n} Out-Of-Fold training windows"
                ),
                member_weights=member_weights,
                cqr_mode=chosen_mode,
            )
            summary_payload["exported_bundle"] = {
                "path": str(export_bundle_dir),
                "ensemble_name": chosen_name,
                "cqr_mode": chosen_mode,
                "member_weights_by_family": chosen_fam_w,
            }
            if verbose:
                print(
                    f"\nBundle esportato in {export_bundle_dir} "
                    f"(ensemble={chosen_name}, cqr_mode={chosen_mode})."
                )

    csv_path, md_path = write_summary(reports, Path(output_dir))
    results_path = Path(output_dir) / KFOLD_RESULTS_FILE
    results_path.write_text(json.dumps(_to_jsonable(summary_payload), indent=2), encoding="utf-8")

    if verbose:
        print("\n" + summary_markdown(reports))
        print(f"Riepilogo salvato in: {csv_path}, {md_path} e {results_path}")
    return summary_payload


# =============================================================================
# 5. Dati sintetici per --dummy e CLI
# =============================================================================


def _create_dummy_dataset(root_dir: Path, n_areas: int = 5, n_samples_per_area: int = 12) -> dict[str, Any]:
    """Genera un mini-dataset `.npz`/`.json` sintetico conforme per eseguire `--dummy`."""
    rng = np.random.default_rng(123)
    climates = ("Csa", "BSk", "Cfb", "Dfb")
    root_dir.mkdir(parents=True, exist_ok=True)
    train_dir = root_dir / "train_multi_output_clear_sky"
    train_dir.mkdir(parents=True, exist_ok=True)

    scaler_payload = {
        "mode": "standardization_arcsinh",
        "eps": 1e-5,
        "mean": [0.0] * len(FEATURE_NAMES),
        "var": [1.0] * len(FEATURE_NAMES),
        "target_mean": [0.45, 0.50, 0.32],
        "target_var": [0.03, 0.02, 0.025],
    }
    (train_dir / "scaler.json").write_text(json.dumps(scaler_payload), encoding="utf-8")

    def _write_split(split_dir: Path, area_names: Sequence[str], year: int) -> None:
        split_dir.mkdir(parents=True, exist_ok=True)
        for a_idx, area in enumerate(area_names):
            clim = climates[a_idx % len(climates)]
            hist = np.empty(n_samples_per_area, dtype=object)
            hmask = np.empty(n_samples_per_area, dtype=object)
            fut = np.empty(n_samples_per_area, dtype=object)
            fmask = np.empty(n_samples_per_area, dtype=object)
            target = np.empty((n_samples_per_area, N_FUTURE, N_TARGETS), dtype=np.float32)
            tmask = np.zeros((n_samples_per_area, N_FUTURE, N_TARGETS), dtype=bool)
            pos = np.empty((n_samples_per_area, N_FUTURE), dtype=np.int64)
            clims = np.array([clim] * n_samples_per_area, dtype=object)
            recs = []

            for i in range(n_samples_per_area):
                lh, lf = 8, 12
                h = rng.normal(0.5, 0.1, size=(lh, len(FEATURE_NAMES))).astype(np.float32)
                # Valori fisici sensati per evitare anomalie nelle domain features
                h[:, FEATURE_NAMES.index("humidity")] = rng.uniform(35.0, 85.0, size=lh)
                h[:, FEATURE_NAMES.index("solar_irradiance")] = rng.uniform(50.0, 300.0, size=lh)
                h[:, FEATURE_NAMES.index("rainfall")] = rng.uniform(0.0, 5.0, size=lh)
                h[:, FEATURE_NAMES.index("pressure")] = rng.uniform(1000.0, 1020.0, size=lh)
                h[:, FEATURE_NAMES.index("min_temperature")] = 10.0
                h[:, FEATURE_NAMES.index("avg_temperature")] = 15.0
                h[:, FEATURE_NAMES.index("max_temperature")] = 20.0
                h[:, FEATURE_NAMES.index("thick_clouds")] = 0.05
                h[:, FEATURE_NAMES.index("thin_clouds")] = 0.05
                h[:, FEATURE_NAMES.index("clouds_shadows")] = 0.02
                h[:, -3:] = rng.uniform(0.2, 0.7, size=(lh, 3)).astype(np.float32)

                hm = np.zeros_like(h, dtype=bool)
                hm[1:-1, -3:] = True

                f = rng.normal(0.5, 0.1, size=(lf, len(FEATURE_NAMES))).astype(np.float32)
                f[:, FEATURE_NAMES.index("humidity")] = rng.uniform(35.0, 85.0, size=lf)
                f[:, FEATURE_NAMES.index("solar_irradiance")] = rng.uniform(50.0, 300.0, size=lf)
                f[:, FEATURE_NAMES.index("rainfall")] = rng.uniform(0.0, 5.0, size=lf)
                f[:, FEATURE_NAMES.index("pressure")] = rng.uniform(1000.0, 1020.0, size=lf)
                f[:, FEATURE_NAMES.index("min_temperature")] = 10.0
                f[:, FEATURE_NAMES.index("avg_temperature")] = 15.0
                f[:, FEATURE_NAMES.index("max_temperature")] = 20.0
                f[:, FEATURE_NAMES.index("thick_clouds")] = 0.05
                f[:, FEATURE_NAMES.index("thin_clouds")] = 0.05
                f[:, FEATURE_NAMES.index("clouds_shadows")] = 0.02
                fm = np.zeros_like(f, dtype=bool)
                fm[:, -3:] = True

                hist[i] = h
                hmask[i] = hm
                fut[i] = f
                fmask[i] = fm
                pos[i] = np.array([2, 6, 10], dtype=np.int64)
                target[i] = np.clip(h[-1, -3:][None, :] + rng.normal(0.0, 0.03, size=(3, 3)), -0.9, 0.9)
                recs.append({"climate": clim, "csv": f"{area}_{i}.csv"})

            np.savez(
                split_dir / f"{area}.npz",
                history=hist,
                history_mask=hmask,
                future=fut,
                future_mask=fmask,
                target=target,
                target_mask=tmask,
                future_target_positions=pos,
                climate=clims,
            )
            meta = {
                "feature_names": list(FEATURE_NAMES),
                "target_names": list(TARGET_NAMES),
                "metadata_records": recs,
            }
            (split_dir / f"{area}.json").write_text(json.dumps(meta), encoding="utf-8")

    train_areas = [f"AREA_{i}" for i in range(n_areas)]
    _write_split(train_dir, train_areas, 2019)
    _write_split(root_dir / "val_chopped_multi_output_clear_sky", ["AREA_0", "AREA_1"], 2020)
    _write_split(root_dir / "ood-s_chopped_multi_output_clear_sky", ["45.25", "50.25"], 2019)
    _write_split(root_dir / "ood-t_chopped_multi_output_clear_sky", ["AREA_0", "AREA_1"], 2022)

    cfg = copy.deepcopy(load_config())
    cfg["data"]["root"] = str(root_dir)
    cfg["data"]["train_areas_file"] = None
    cfg["data"]["train_areas"] = train_areas
    cfg["training"]["epochs"] = 2
    cfg["training"]["batch_size"] = 8
    cfg["training"]["device"] = "cpu"
    return cfg


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validazione K-Fold geografica per area e calibrazione OOF.")
    p.add_argument("--config", type=Path, default=None, help="File config YAML (default: config.yaml)")
    p.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS, help="Numero di fold geografici (default: 5)")
    p.add_argument(
        "--families",
        nargs="+",
        default=list(DEFAULT_FAMILIES),
        help="Famiglie da addestrare/valutare (default: residual_mlp gru_encdec transformer gbdt)",
    )
    p.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=None,
        help="Sottoinsieme opzionale di indici fold da addestrare (0..K-1)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Cartella dei checkpoint e report K-fold (default: runs/kfold_5)",
    )
    p.add_argument(
        "--splits",
        nargs="+",
        default=list(DEFAULT_EVAL_SPLITS),
        help="Split di test da valutare oltre a OOF (default: id ood_s ood_t)",
    )
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    p.add_argument("--batch-size", type=int, default=None, help="Batch size per inferenza")
    p.add_argument("--audit-only", action="store_true", help="Genera e verifica solo kfold_split.json")
    p.add_argument("--eval-only", action="store_true", help="Valuta i checkpoint già salvati senza addestrare")
    p.add_argument("--no-resume", action="store_true", help="Riaddestra anche se il checkpoint del fold esiste")
    p.add_argument("--save-preds", action="store_true", help="Salva predizioni .npz per error/area analysis")
    p.add_argument("--no-plots", action="store_true", help="Salta la generazione dei grafici")
    p.add_argument(
        "--export-bundle",
        type=Path,
        default=None,
        help="Esporta il bundle auto-contenuto nella cartella indicata",
    )
    p.add_argument(
        "--bundle-cqr-mode",
        choices=("per_step", "by_days", "auto"),
        default="per_step",
        help="Modalità CQR salvata nel bundle esportato (default: per_step)",
    )
    p.add_argument("--dummy", action="store_true", help="Esecuzione sintetica veloce senza DATA/")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.n_folds < 2:
        raise ValueError(f"--n-folds deve essere >= 2, trovato {args.n_folds}.")

    if args.dummy:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = _create_dummy_dataset(tmp_path / "DATA", n_areas=max(args.n_folds, 5))
            out_dir = tmp_path / "runs_kfold"
            splits_meta = make_kfold_splits(cfg, n_folds=args.n_folds, project_root=PROJECT_ROOT)
            audit = write_kfold_audit(splits_meta, out_dir, expected_areas=resolve_train_areas(cfg))
            print(f"[dummy] Audit K-fold: {audit['status']} ({audit['n_folds']} fold, {audit['total_samples']} campioni)")
            if args.audit_only:
                return 0
            fams = [f for f in args.families if f in ("residual_mlp", "gbdt")] or ["residual_mlp", "gbdt"]
            train_kfold_models(
                cfg,
                families=fams,
                n_folds=args.n_folds,
                folds=args.folds,
                output_dir=out_dir,
                resume=not args.no_resume,
                project_root=PROJECT_ROOT,
            )
            evaluate_kfold_ensemble(
                cfg,
                splits_meta,
                families=fams,
                n_folds=args.n_folds,
                output_dir=out_dir,
                test_splits=args.splits,
                device="cpu",
                batch_size=8,
                save_preds=args.save_preds,
                make_plots=not args.no_plots,
                export_bundle_dir=(tmp_path / "bundle") if args.export_bundle is None else args.export_bundle,
                bundle_cqr_mode=args.bundle_cqr_mode,
                project_root=PROJECT_ROOT,
            )
        return 0

    cfg = load_config(args.config) if args.config is not None else load_config()
    out_dir = args.output_dir if args.output_dir.is_absolute() else (PROJECT_ROOT / args.output_dir)

    allowed = resolve_train_areas(cfg, project_root=PROJECT_ROOT)
    train_dir = PROJECT_ROOT / cfg["data"]["root"] / cfg["data"]["splits"]["train"]
    area_infos = collect_area_infos(train_dir, allowed_areas=allowed)
    splits_meta = make_kfold_splits(cfg, n_folds=args.n_folds, area_infos=area_infos, project_root=PROJECT_ROOT)
    audit = write_kfold_audit(splits_meta, out_dir, expected_areas=allowed, area_infos=area_infos)

    print(
        f"Audit K-Fold: {audit['status']} | {audit['n_folds']} fold | "
        f"{audit['n_areas']} aree | {audit['total_samples']:,} campioni"
    )
    for rec in audit["folds"]:
        clim_str = ", ".join(f"{k}:{v}" for k, v in sorted(rec["val_climate_counts"].items()))
        print(
            f"  Fold {rec['fold']}: val={rec['n_val']:5d} ({100 * rec['val_fraction']:5.2f}%) "
            f"| {rec['n_val_areas']} aree {rec['val_areas']} | climi [{clim_str}]"
        )

    if args.audit_only:
        return 0

    if not args.eval_only:
        train_kfold_models(
            cfg,
            families=args.families,
            n_folds=args.n_folds,
            folds=args.folds,
            output_dir=out_dir,
            resume=not args.no_resume,
            project_root=PROJECT_ROOT,
        )

    if args.folds is not None and not args.eval_only:
        print("\nAddestramento parziale su sottoinsieme di fold completato (--folds). Salto valutazione OOF completa.")
        return 0

    evaluate_kfold_ensemble(
        cfg,
        splits_meta,
        families=args.families,
        n_folds=args.n_folds,
        output_dir=out_dir,
        test_splits=args.splits,
        device=args.device,
        batch_size=args.batch_size,
        save_preds=args.save_preds,
        make_plots=not args.no_plots,
        export_bundle_dir=args.export_bundle,
        bundle_cqr_mode=args.bundle_cqr_mode,
        project_root=PROJECT_ROOT,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
