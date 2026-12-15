"""Pipeline di preprocessing: normalizzazione `standardization_arcsinh` e split train/val.

Questo modulo implementa lo Step 3 della pipeline dati:
1. `ArcsinhScaler`: caricamento del solo `scaler.json` dello split di train,
   trasformazione `standardization_arcsinh` e trasformazione inversa per feature,
   target e predizioni `(B, 3, 3, 3)` (supporta sia `np.ndarray` sia `torch.Tensor`).
2. Split `train` / `val`:
   - `val_split_by: "area"` con opzione `val_balance_climate: true` per dividere
     le aree geografiche del train senza overlap, bilanciando sia la frazione
     complessiva di campioni (`val_fraction`) sia le classi climatiche di Köppen;
   - `val_split_by: "random"` per split casuale riproducibile a livello di campione.

Specifica del contratto del batch in `docs/batch_contract.md`.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence, TypeVar, overload

import numpy as np
import torch

from src.config import PROJECT_ROOT, load_config
from src.contract import (
    DOMAIN_CHLOROPHYLL_FEATURES,
    DOMAIN_FEATURE_NAMES,
    FEATURE_NAMES,
    N_DEFAULT_FEATURES,
    N_TARGETS,
)

ArrayLike = TypeVar("ArrayLike", np.ndarray, torch.Tensor)

SUPPORTED_SCALER_MODE = "standardization_arcsinh"

# Indici colonne canoniche grezze usate per calcolare le feature di dominio e il masking del vento
_COL_WIND = FEATURE_NAMES.index("wind")
_COL_HUM = FEATURE_NAMES.index("humidity")
_COL_IRR = FEATURE_NAMES.index("solar_irradiance")
_COL_RAIN = FEATURE_NAMES.index("rainfall")
_COL_PRESS = FEATURE_NAMES.index("pressure")
_COL_TAVG = FEATURE_NAMES.index("avg_temperature")
_COL_TMIN = FEATURE_NAMES.index("min_temperature")
_COL_TMAX = FEATURE_NAMES.index("max_temperature")
_COL_THICK = FEATURE_NAMES.index("thick_clouds")
_COL_THIN = FEATURE_NAMES.index("thin_clouds")
_COL_SHADOW = FEATURE_NAMES.index("clouds_shadows")
_COL_NDVI = FEATURE_NAMES.index("target_history_avg_NDVI_clear_sky")
_COL_GNDVI = FEATURE_NAMES.index("target_history_avg_GNDVI_clear_sky")
_COL_EVI = FEATURE_NAMES.index("target_history_avg_EVI_clear_sky")

WEATHER_TEMP_POLICIES: tuple[str, ...] = ("mask_triplet", "ignore")

# Opzione legacy (disattivata nel default `config.yaml`, dove `wind` è esclusa in
# `drop_features: [wind]`): statistiche (media e varianza) del solo vento positivo
# (`wind > 0.0`) precalcolate su tutte le 84 aree storiche di `DATA/train_multi_output_clear_sky`
# (escludendo gli zeri anomali delle 32/84 aree con stazioni E-OBS mancanti). Usate da
# `ArcsinhScaler.from_config` solo se si riattiva `preprocessing.mask_wind_zeros: true`.
TRAIN_WIND_POSITIVE_MEAN: float = 2.540522890859
TRAIN_WIND_POSITIVE_VAR: float = 1.153604064830


# =============================================================================
# 0. Trasformazioni fisiche di dominio (zero interpolazione, zero leakage)
# =============================================================================


def apply_wind_zero_mask(
    values: np.ndarray,
    masks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Funzione legacy: marca `wind == 0.0` come dato mancante (`mask = True`, valore `NaN`).

    Mantenuta per sola retrocompatibilità quando `preprocessing.mask_wind_zeros: true`
    (disattivata di default perché `wind` viene rimossa in `drop_features: [wind]`).
    Motivazione (Domain EDA, `docs/domain_eda.md`): molte aree presentano `wind == 0.0` in
    >95% dei giorni (stazioni anemometriche E-OBS mancanti codificate con `0.0`).
    """
    out_val = values.copy()
    out_mask = masks.copy()
    zero_wind = (~out_mask[:, _COL_WIND]) & np.isfinite(out_val[:, _COL_WIND]) & (out_val[:, _COL_WIND] == 0.0)
    if np.any(zero_wind):
        out_mask[zero_wind, _COL_WIND] = True
        out_val[zero_wind, _COL_WIND] = np.nan
    return out_val, out_mask


def apply_history_weather_qc(
    values: np.ndarray,
    masks: np.ndarray,
    *,
    temp_tolerance: float = 1.0,
    temp_policy: str = "mask_triplet",
) -> tuple[np.ndarray, np.ndarray]:
    """Controllo di coerenza fisica sulle covariate meteo storiche (E-OBS).

    Segnala come mancanti (`mask = True`, valore `NaN`) le misure storiche
    osservate che violano i limiti fisici delle variabili E-OBS:
    - `wind < 0`, `solar_irradiance < 0`, `rainfall < 0`;
    - `humidity < 0` o `humidity > 100`;
    - `pressure <= 0`;
    - inversioni termiche oltre `temp_tolerance` °C tra `(min_temperature, avg_temperature, max_temperature)`:
      con `temp_policy="mask_triplet"` invalida tutti i membri osservati della terna nella riga;
      con `temp_policy="ignore"` salta il controllo termico mantenendo i controlli scalari.
    """
    if not np.isfinite(temp_tolerance) or temp_tolerance < 0.0:
        raise ValueError(
            f"temp_tolerance deve essere finito e >= 0, trovato {temp_tolerance}."
        )
    if temp_policy not in WEATHER_TEMP_POLICIES:
        raise ValueError(
            f"temp_policy non valido: '{temp_policy}'. Validi: {WEATHER_TEMP_POLICIES}."
        )

    out_dtype = values.dtype if np.issubdtype(np.asarray(values).dtype, np.floating) else np.float32
    out_val = np.array(values, dtype=out_dtype, copy=True)
    out_mask = np.array(masks, dtype=bool, copy=True)
    if out_val.ndim != 2 or out_val.shape != out_mask.shape or out_val.shape[1] != N_DEFAULT_FEATURES:
        raise ValueError(
            f"Attesi array 2D (N_rows, {N_DEFAULT_FEATURES}), trovati values={out_val.shape}, masks={out_mask.shape}."
        )

    valid = (~out_mask) & np.isfinite(out_val)
    invalid = np.zeros_like(out_mask, dtype=bool)

    for col in (_COL_WIND, _COL_IRR, _COL_RAIN):
        invalid[:, col] |= valid[:, col] & (out_val[:, col] < 0.0)
    invalid[:, _COL_HUM] |= valid[:, _COL_HUM] & ((out_val[:, _COL_HUM] < 0.0) | (out_val[:, _COL_HUM] > 100.0))
    invalid[:, _COL_PRESS] |= valid[:, _COL_PRESS] & (out_val[:, _COL_PRESS] <= 0.0)

    if temp_policy == "mask_triplet":
        tol = float(temp_tolerance)
        inconsistent = (
            (valid[:, _COL_TMIN] & valid[:, _COL_TAVG] & (out_val[:, _COL_TMIN] > out_val[:, _COL_TAVG] + tol))
            | (valid[:, _COL_TAVG] & valid[:, _COL_TMAX] & (out_val[:, _COL_TAVG] > out_val[:, _COL_TMAX] + tol))
            | (valid[:, _COL_TMIN] & valid[:, _COL_TMAX] & (out_val[:, _COL_TMIN] > out_val[:, _COL_TMAX] + tol))
        )
        if np.any(inconsistent):
            for col in (_COL_TAVG, _COL_TMIN, _COL_TMAX):
                invalid[:, col] |= inconsistent & valid[:, col]

    if np.any(invalid):
        out_mask[invalid] = True
        out_val[invalid] = np.nan
    return out_val, out_mask


def apply_future_weather_clip(
    values: np.ndarray,
    masks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Clipping ai limiti fisici delle sole covariate meteo future rumorose con unità note.

    Preserva intatte le maschere di disponibilità (nessuna modifica a `masks`).
    - `wind`, `solar_irradiance`, `rainfall` -> `>= 0.0`;
    - `humidity` -> `[0.0, 100.0]`.
    Non interviene su `pressure`, temperature né sulle colonne delle nubi.
    """
    out_dtype = values.dtype if np.issubdtype(np.asarray(values).dtype, np.floating) else np.float32
    out_val = np.array(values, dtype=out_dtype, copy=True)
    out_mask = np.array(masks, dtype=bool, copy=True)
    if out_val.ndim != 2 or out_val.shape != out_mask.shape or out_val.shape[1] != N_DEFAULT_FEATURES:
        raise ValueError(
            f"Attesi array 2D (N_rows, {N_DEFAULT_FEATURES}), trovati values={out_val.shape}, masks={out_mask.shape}."
        )

    valid = (~out_mask) & np.isfinite(out_val)
    for col in (_COL_WIND, _COL_IRR, _COL_RAIN):
        sel = valid[:, col]
        if np.any(sel):
            out_val[sel, col] = np.maximum(out_val[sel, col], 0.0)

    sel_hum = valid[:, _COL_HUM]
    if np.any(sel_hum):
        out_val[sel_hum, _COL_HUM] = np.clip(out_val[sel_hum, _COL_HUM], 0.0, 100.0)

    return out_val, out_mask


def compute_domain_features(
    raw_values: np.ndarray,
    raw_masks: np.ndarray,
    domain_names: Sequence[str] = DOMAIN_FEATURE_NAMES,
    *,
    is_future: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcola in modo vettorizzato le feature biofisiche e agrometeorologiche derivate.

    Invarianti garantite:
    - **Zero interpolazione**: ogni giorno in cui una variabile sorgente è mancante (`mask=True`
      o `NaN`) resta `NaN` con `mask=True` anche nella feature derivata.
    - **Zero leakage futuro**: se `is_future=True`, tutte le feature in `DOMAIN_CHLOROPHYLL_FEATURES`
      sono interamente `NaN` con `mask=True` al 100%.
    - **Nessuna ridondanza sui trend**: le derivate temporali clear-sky (ΔI, ΔI/Δt)
      sono calcolate esclusivamente in `src/models/common.py:extract_clear_sky_trends`.

    Args:
        raw_values: array `(N_rows, 21)` sulle unità fisiche grezze (prima dello scaler e di `drop_features`).
        raw_masks: array bool `(N_rows, 21)` (`True` = mancante).
        domain_names: sequenza ordinata di nomi da `DOMAIN_FEATURE_NAMES`.
        is_future: `True` per la sequenza `future`, `False` per `history`.

    Returns:
        `(dom_values, dom_masks)` di shape `(N_rows, len(domain_names))`, rispettivamente `float32` e `bool`.
    """
    n_rows = int(raw_values.shape[0])
    k = len(domain_names)
    if k == 0:
        return (
            np.empty((n_rows, 0), dtype=np.float32),
            np.empty((n_rows, 0), dtype=bool),
        )

    unknown = [name for name in domain_names if name not in DOMAIN_FEATURE_NAMES]
    if unknown:
        raise ValueError(
            f"Feature di dominio non riconosciute: {unknown}. Valide: {list(DOMAIN_FEATURE_NAMES)}."
        )

    eff_mask = raw_masks | ~np.isfinite(raw_values)
    needed = set(domain_names)
    computed_val: dict[str, np.ndarray] = {}
    computed_msk: dict[str, np.ndarray] = {}

    def _col(col_idx: int) -> tuple[np.ndarray, np.ndarray]:
        m = eff_mask[:, col_idx]
        v = np.where(m, np.nan, raw_values[:, col_idx].astype(np.float64, copy=False))
        return v, m

    # 1. Vapor Pressure Deficit (kPa, formula di Tetens su T_avg e RH)
    if "vpd" in needed:
        tavg, m_tavg = _col(_COL_TAVG)
        rh, m_rh = _col(_COL_HUM)
        m = m_tavg | m_rh
        tc = np.clip(np.where(m, 0.0, tavg), -60.0, 60.0)
        rh_frac = np.clip(np.where(m, 0.0, rh) / 100.0, 0.0, 1.0)
        vpd = 0.6108 * np.exp((17.27 * tc) / (tc + 237.3)) * (1.0 - rh_frac)
        computed_val["vpd"] = np.where(m, np.nan, vpd).astype(np.float32)
        computed_msk["vpd"] = m

    # 2. Growing Degree Days (base 5.0 °C per cereali europei)
    if "gdd" in needed:
        tavg, m_tavg = _col(_COL_TAVG)
        gdd = np.maximum(0.0, np.where(m_tavg, 0.0, tavg) - 5.0)
        computed_val["gdd"] = np.where(m_tavg, np.nan, gdd).astype(np.float32)
        computed_msk["gdd"] = m_tavg

    # 3. Heat Stress sopra soglia critica 30.0 °C (danno Fotosistema II / senescenza precoce)
    if "heat_stress" in needed:
        tmax, m_tmax = _col(_COL_TMAX)
        hs = np.maximum(0.0, np.where(m_tmax, 0.0, tmax) - 30.0)
        computed_val["heat_stress"] = np.where(m_tmax, np.nan, hs).astype(np.float32)
        computed_msk["heat_stress"] = m_tmax

    # 4. Escursione termica giornaliera DTR = max(0, T_max - T_min)
    if "diurnal_temp_range" in needed:
        tmax, m_tmax = _col(_COL_TMAX)
        tmin, m_tmin = _col(_COL_TMIN)
        m = m_tmax | m_tmin
        dtr = np.maximum(0.0, np.where(m, 0.0, tmax - tmin))
        computed_val["diurnal_temp_range"] = np.where(m, np.nan, dtr).astype(np.float32)
        computed_msk["diurnal_temp_range"] = m

    # 5. Copertura totale nubi + ombre (segnala attenuazione ottica residua nei giorni clear-sky)
    if "cloud_cover_total" in needed:
        thk, m_thk = _col(_COL_THICK)
        thn, m_thn = _col(_COL_THIN)
        shd, m_shd = _col(_COL_SHADOW)
        m = m_thk | m_thn | m_shd
        tot = np.maximum(0.0, np.where(m, 0.0, thk + thn + shd))
        computed_val["cloud_cover_total"] = np.where(m, np.nan, tot).astype(np.float32)
        computed_msk["cloud_cover_total"] = m

    # 6-7. Feature bio-ottiche della clorofilla (SOLO su history clear-sky)
    chl_needed = needed & set(DOMAIN_CHLOROPHYLL_FEATURES)
    if chl_needed:
        if is_future:
            nan_col = np.full(n_rows, np.nan, dtype=np.float32)
            true_col = np.ones(n_rows, dtype=bool)
            for name in chl_needed:
                computed_val[name] = nan_col.copy()
                computed_msk[name] = true_col.copy()
        else:
            gndvi, m_g = _col(_COL_GNDVI)
            g_clip = np.clip(np.where(m_g, 0.0, gndvi), -0.95, 0.95)

            if "ci_green_clear_sky" in chl_needed:
                cig = (2.0 * g_clip) / (1.0 - g_clip)
                computed_val["ci_green_clear_sky"] = np.where(m_g, np.nan, cig).astype(np.float32)
                computed_msk["ci_green_clear_sky"] = m_g

            if "green_red_ratio_clear_sky" in chl_needed:
                ndvi, m_n = _col(_COL_NDVI)
                m_gn = m_g | m_n
                n_clip = np.clip(np.where(m_gn, 0.0, ndvi), -0.95, 0.95)
                g_c2 = np.clip(np.where(m_gn, 0.0, gndvi), -0.95, 0.95)
                gr = ((1.0 - g_c2) / (1.0 + g_c2)) * ((1.0 + n_clip) / (1.0 - n_clip))
                computed_val["green_red_ratio_clear_sky"] = np.where(m_gn, np.nan, gr).astype(np.float32)
                computed_msk["green_red_ratio_clear_sky"] = m_gn

    out_values = np.column_stack([computed_val[name] for name in domain_names]).astype(np.float32, copy=False)
    out_masks = np.column_stack([computed_msk[name] for name in domain_names]).astype(bool, copy=False)
    return out_values, out_masks


def compute_domain_feature_stats(
    train_dir: str | Path,
    domain_names: Sequence[str] = DOMAIN_FEATURE_NAMES,
    *,
    allowed_areas: Sequence[str] | None = None,
    indices: Sequence[int] | np.ndarray | None = None,
    mask_wind_zeros: bool = False,
    clean_history_weather: bool = False,
    weather_temp_tolerance: float = 1.0,
    weather_temp_policy: str = "mask_triplet",
) -> tuple[dict[str, float], dict[str, float]]:
    """Calcola media e varianza delle feature di dominio sulle sole osservazioni di training.

    Supporta il filtraggio per `allowed_areas` (es. le sole aree di `train`, escludendo
    `val` e le aree scartate `crop < 60%`) oppure per `indices` globali (es. i soli
    indici di `fitting` nella validazione spazio-temporale), applicando gli stessi
    controlli fisici (`mask_wind_zeros`, `clean_history_weather`) di `VegetationDataset`.
    Non usa mai dati fuori dal train né `future_noise` (legge solo `history` e `history_mask`).
    """
    if allowed_areas is not None and indices is not None:
        raise ValueError("Specificare solo uno tra `allowed_areas` e `indices`, non entrambi.")

    t_dir = Path(train_dir)
    npz_files = sorted(t_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"Nessun file .npz trovato in {t_dir}")

    area_filter: set[str] | None = set(allowed_areas) if allowed_areas is not None else None
    if area_filter is not None:
        available = {p.stem for p in npz_files}
        missing = sorted(area_filter - available)
        if missing:
            raise ValueError(f"Aree richieste non presenti in {t_dir}: {missing}")

    sorted_req_indices: np.ndarray | None = None
    if indices is not None:
        sorted_req_indices = np.sort(np.asarray(indices, dtype=np.int64))
        if sorted_req_indices.ndim != 1:
            raise ValueError("`indices` deve essere un array/sequenza 1D.")
        if sorted_req_indices.size == 0:
            raise ValueError("`indices` non può essere vuoto.")
        if sorted_req_indices[0] < 0:
            raise IndexError(f"Indice negativo non valido in `indices`: {sorted_req_indices[0]}")

    k = len(domain_names)
    if k == 0:
        return {}, {}

    sums = np.zeros(k, dtype=np.float64)
    sq_sums = np.zeros(k, dtype=np.float64)
    cnts = np.zeros(k, dtype=np.int64)
    global_cursor = 0

    for npz_path in npz_files:
        if area_filter is not None and npz_path.stem not in area_filter:
            continue

        with np.load(npz_path, allow_pickle=True) as d:
            h_arr = d["history"]
            hm_arr = d["history_mask"]
            n = len(h_arr)
            area_start = global_cursor
            area_end = global_cursor + n
            global_cursor = area_end

            if n == 0:
                continue

            if sorted_req_indices is not None:
                lo = int(np.searchsorted(sorted_req_indices, area_start, side="left"))
                hi = int(np.searchsorted(sorted_req_indices, area_end, side="left"))
                if lo == hi:
                    continue
                local_sel = sorted_req_indices[lo:hi] - area_start
                h_sel = h_arr[local_sel]
                hm_sel = hm_arr[local_sel]
            else:
                h_sel = h_arr
                hm_sel = hm_arr

            h_cat = np.concatenate(list(h_sel), axis=0).astype(np.float32, copy=False)
            hm_cat = np.concatenate(list(hm_sel), axis=0).astype(bool, copy=False) | ~np.isfinite(h_cat)

            if mask_wind_zeros:
                h_cat, hm_cat = apply_wind_zero_mask(h_cat, hm_cat)
            if clean_history_weather:
                h_cat, hm_cat = apply_history_weather_qc(
                    h_cat,
                    hm_cat,
                    temp_tolerance=weather_temp_tolerance,
                    temp_policy=weather_temp_policy,
                )

            dom_val, dom_msk = compute_domain_features(
                h_cat, hm_cat, domain_names, is_future=False
            )
            for j in range(k):
                valid = ~dom_msk[:, j] & np.isfinite(dom_val[:, j])
                v = dom_val[valid, j].astype(np.float64)
                sums[j] += v.sum()
                sq_sums[j] += np.dot(v, v)
                cnts[j] += v.size

    if sorted_req_indices is not None and sorted_req_indices[-1] >= global_cursor:
        raise IndexError(
            f"Indice {sorted_req_indices[-1]} fuori range per split con {global_cursor} campioni."
        )

    if np.any(cnts == 0):
        empty_names = [domain_names[j] for j in range(k) if cnts[j] == 0]
        raise ValueError(f"Nessuna osservazione valida trovata nel train per: {empty_names}")

    means = sums / cnts
    vars_ = np.maximum(sq_sums / cnts - means ** 2, 0.0)
    mean_dict = {domain_names[j]: float(means[j]) for j in range(k)}
    var_dict = {domain_names[j]: float(vars_[j]) for j in range(k)}
    return mean_dict, var_dict


def compute_positive_wind_stats(train_dir: str | Path) -> tuple[float, float]:
    """Calcola `(mean, var)` del solo vento positivo (`wind > 0.0`) su `history` del `train`."""
    split_path = Path(train_dir)
    npz_files = sorted(split_path.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"Nessun file .npz trovato in {split_path}")

    total_sum = 0.0
    total_sq = 0.0
    total_cnt = 0
    for npz_path in npz_files:
        with np.load(npz_path, allow_pickle=True) as d:
            h_cat = np.concatenate([w[:, _COL_WIND] for w in d["history"]]).astype(np.float64)
            hm_cat = np.concatenate([m[:, _COL_WIND] for m in d["history_mask"]])
        valid = (~hm_cat) & np.isfinite(h_cat) & (h_cat > 0.0)
        v = h_cat[valid]
        total_sum += float(v.sum())
        total_sq += float(np.dot(v, v))
        total_cnt += int(v.size)

    if total_cnt == 0:
        raise ValueError("Nessuna osservazione positiva di vento trovata nel train.")
    mean = total_sum / total_cnt
    var = max(total_sq / total_cnt - mean ** 2, 0.0)
    return float(mean), float(var)


# =============================================================================
# 1. Scaler standardization_arcsinh (solo da scaler.json del train)
# =============================================================================


class ArcsinhScaler:
    """Trasformazione `standardization_arcsinh` e inversa dalle statistiche del train.

    Formula diretta:
        z = (x - mean) / sqrt(var + eps)
        y = arcsinh(z)

    Formula inversa:
        x = sinh(y) * sqrt(var + eps) + mean

    I `NaN` presenti in ingresso vengono preservati (nessuna interpolazione).
    """

    def __init__(
        self,
        mean: Sequence[float] | np.ndarray,
        var: Sequence[float] | np.ndarray,
        target_mean: Sequence[float] | np.ndarray,
        target_var: Sequence[float] | np.ndarray,
        *,
        eps: float = 1e-5,
        mode: str = SUPPORTED_SCALER_MODE,
        domain_mean: Mapping[str, float] | None = None,
        domain_var: Mapping[str, float] | None = None,
    ) -> None:
        if mode != SUPPORTED_SCALER_MODE:
            raise ValueError(
                f"Modalità scaler non supportata: '{mode}'. Attesa '{SUPPORTED_SCALER_MODE}'."
            )
        if eps <= 0.0:
            raise ValueError(f"eps deve essere strettamente positivo, trovato {eps}.")

        self.mode = mode
        self.eps = float(eps)

        self.mean = np.asarray(mean, dtype=np.float64)
        self.var = np.asarray(var, dtype=np.float64)
        self.target_mean = np.asarray(target_mean, dtype=np.float64)
        self.target_var = np.asarray(target_var, dtype=np.float64)

        if self.mean.ndim != 1 or self.var.ndim != 1 or self.mean.shape != self.var.shape:
            raise ValueError(
                f"mean {self.mean.shape} e var {self.var.shape} devono essere vettori 1D di uguale lunghezza."
            )
        if len(self.mean) != N_DEFAULT_FEATURES:
            raise ValueError(
                f"Attese {N_DEFAULT_FEATURES} feature nello scaler, trovate {len(self.mean)}."
            )
        if (
            self.target_mean.ndim != 1
            or self.target_var.ndim != 1
            or self.target_mean.shape != self.target_var.shape
        ):
            raise ValueError(
                f"target_mean {self.target_mean.shape} e target_var {self.target_var.shape} "
                "devono essere vettori 1D di uguale lunghezza."
            )
        if len(self.target_mean) != N_TARGETS:
            raise ValueError(
                f"Attesi {N_TARGETS} target nello scaler, trovati {len(self.target_mean)}."
            )
        if not (
            np.all(np.isfinite(self.mean))
            and np.all(np.isfinite(self.var))
            and np.all(np.isfinite(self.target_mean))
            and np.all(np.isfinite(self.target_var))
        ):
            raise ValueError("Lo scaler contiene valori non finiti (NaN o Inf).")
        if np.any(self.var < 0.0) or np.any(self.target_var < 0.0):
            raise ValueError("Le varianze nello scaler non possono essere negative.")

        self.std = np.sqrt(self.var + self.eps)
        self.target_std = np.sqrt(self.target_var + self.eps)

        if (domain_mean is None) != (domain_var is None):
            raise ValueError("domain_mean e domain_var devono essere entrambi valorizzati oppure entrambi None.")
        d_mean_src = {} if domain_mean is None else domain_mean
        d_var_src = {} if domain_var is None else domain_var
        self.domain_mean: dict[str, float] = {str(k): float(v) for k, v in d_mean_src.items()}
        self.domain_var: dict[str, float] = {str(k): float(v) for k, v in d_var_src.items()}
        if set(self.domain_mean) != set(self.domain_var):
            raise ValueError("domain_mean e domain_var devono avere le stesse chiavi.")
        if any(not np.isfinite(v) for v in self.domain_mean.values()) or any(
            (not np.isfinite(v)) or v < 0.0 for v in self.domain_var.values()
        ):
            raise ValueError("domain_mean/domain_var contengono valori non finiti o varianze negative.")
        self.domain_std: dict[str, float] = {
            k: float(np.sqrt(self.domain_var[k] + self.eps)) for k in self.domain_mean
        }

    def with_domain_stats(
        self,
        domain_mean: Mapping[str, float],
        domain_var: Mapping[str, float],
    ) -> "ArcsinhScaler":
        """Restituisce una copia dello scaler con `domain_mean` e `domain_var` impostati."""
        return ArcsinhScaler(
            mean=self.mean,
            var=self.var,
            target_mean=self.target_mean,
            target_var=self.target_var,
            eps=self.eps,
            mode=self.mode,
            domain_mean=domain_mean,
            domain_var=domain_var,
        )

    def domain_stats_dict(self) -> dict[str, dict[str, float]] | None:
        """Restituisce `{"mean": ..., "var": ...}` delle feature di dominio se presenti, altrimenti None."""
        if not self.domain_mean:
            return None
        return {
            "mean": {str(k): float(v) for k, v in self.domain_mean.items()},
            "var": {str(k): float(v) for k, v in self.domain_var.items()},
        }

    @classmethod
    def from_json(cls, path: str | Path) -> "ArcsinhScaler":
        """Carica lo scaler da un file `scaler.json`."""
        scaler_path = Path(path)
        if not scaler_path.is_file():
            raise FileNotFoundError(f"File scaler non trovato: {scaler_path}")
        with open(scaler_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            mean=data["mean"],
            var=data["var"],
            target_mean=data["target_mean"],
            target_var=data["target_var"],
            eps=float(data.get("eps", 1e-5)),
            mode=str(data.get("mode", "")),
        )

    def with_positive_wind_stats(
        self,
        wind_mean: float = TRAIN_WIND_POSITIVE_MEAN,
        wind_var: float = TRAIN_WIND_POSITIVE_VAR,
    ) -> "ArcsinhScaler":
        """Restituisce una copia dello scaler con `mean/var` del vento stimati sul solo `wind > 0`."""
        new_mean = self.mean.copy()
        new_var = self.var.copy()
        new_mean[_COL_WIND] = float(wind_mean)
        new_var[_COL_WIND] = float(wind_var)
        return ArcsinhScaler(
            mean=new_mean,
            var=new_var,
            target_mean=self.target_mean,
            target_var=self.target_var,
            eps=self.eps,
            mode=self.mode,
            domain_mean=self.domain_mean,
            domain_var=self.domain_var,
        )

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any] | None = None,
        *,
        project_root: Path = PROJECT_ROOT,
        train_val_split: TrainValSplit | None = None,
        domain_stats: Mapping[str, Mapping[str, float]] | None = None,
        fit_indices: Sequence[int] | np.ndarray | None = None,
    ) -> "ArcsinhScaler":
        """Carica lo scaler del train da `config.yaml` e stima eventuali stats di dominio sul solo train.

        - Le statistiche delle 21 feature base e dei 3 target provengono da `data.scaler_file`
          (`scaler.json` ufficiale dei docenti; se `mask_wind_zeros` è True, aggiorna `wind` su `wind > 0`).
        - Se `domain_stats` è fornito (es. caricato da `best.pt`), lo applica direttamente.
        - Altrimenti, se `preprocessing.domain_features` è non vuoto e `normalize_features` è True,
          stima `(domain_mean, domain_var)` esclusivamente sul sottoinsieme di training effettivo
          (`fit_indices` oppure `train_val_split.train_areas` / `train_indices`), applicando gli stessi
          controlli fisici (`clean_history_weather`, `mask_wind_zeros`). Zero leakage verso `val` o test.
        """
        if cfg is None:
            cfg = load_config()
        data_cfg = cfg["data"]
        prep = cfg.get("preprocessing") or {}
        scaler_path = Path(project_root) / data_cfg["root"] / data_cfg["scaler_file"]
        scaler = cls.from_json(scaler_path)
        mask_wind_zeros = bool(prep.get("mask_wind_zeros", False))
        if mask_wind_zeros:
            scaler = scaler.with_positive_wind_stats()

        domain_names = tuple(str(f) for f in (prep.get("domain_features") or []))
        if domain_stats is not None:
            scaler = scaler.with_domain_stats(domain_stats["mean"], domain_stats["var"])
        elif domain_names and bool(prep.get("normalize_features", True)):
            train_dir = Path(project_root) / data_cfg["root"] / data_cfg["splits"]["train"]
            qc_kwargs = {
                "mask_wind_zeros": mask_wind_zeros,
                "clean_history_weather": bool(prep.get("clean_history_weather", False)),
                "weather_temp_tolerance": float(prep.get("weather_temp_tolerance", 1.0)),
                "weather_temp_policy": str(prep.get("weather_temp_policy", "mask_triplet")),
            }
            if fit_indices is not None:
                d_mean, d_var = compute_domain_feature_stats(
                    train_dir, domain_names, indices=fit_indices, **qc_kwargs
                )
            else:
                split = train_val_split if train_val_split is not None else make_train_val_split(
                    cfg, project_root=project_root
                )
                if split.mode == "area":
                    d_mean, d_var = compute_domain_feature_stats(
                        train_dir, domain_names, allowed_areas=split.train_areas, **qc_kwargs
                    )
                elif split.mode == "random":
                    d_mean, d_var = compute_domain_feature_stats(
                        train_dir, domain_names, indices=split.train_indices, **qc_kwargs
                    )
                else:
                    raise ValueError(f"Modalità TrainValSplit non riconosciuta: {split.mode}")
            scaler = scaler.with_domain_stats(d_mean, d_var)
        return scaler

    # ------------------------------------------------------------------
    # Helper interni per NumPy e PyTorch
    # ------------------------------------------------------------------

    @staticmethod
    def _reshape_stats_np(
        stats: np.ndarray,
        ndim: int,
        axis: int,
        dtype: np.dtype,
    ) -> np.ndarray:
        norm_axis = axis % ndim
        shape = [1] * ndim
        shape[norm_axis] = stats.shape[0]
        return stats.astype(dtype, copy=False).reshape(shape)

    @staticmethod
    def _reshape_stats_torch(
        stats: np.ndarray,
        ref: torch.Tensor,
        axis: int,
    ) -> torch.Tensor:
        norm_axis = axis % ref.ndim
        shape = [1] * ref.ndim
        shape[norm_axis] = stats.shape[0]
        return torch.as_tensor(stats, dtype=ref.dtype, device=ref.device).reshape(shape)

    def _select_feature_stats(
        self,
        feature_indices: Sequence[int] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if feature_indices is None:
            return self.mean, self.std
        idx = np.asarray(feature_indices, dtype=np.int64)
        return self.mean[idx], self.std[idx]

    @overload
    def _apply_forward(
        self,
        x: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        axis: int,
    ) -> np.ndarray: ...

    @overload
    def _apply_forward(
        self,
        x: torch.Tensor,
        mean: np.ndarray,
        std: np.ndarray,
        axis: int,
    ) -> torch.Tensor: ...

    def _apply_forward(
        self,
        x: np.ndarray | torch.Tensor,
        mean: np.ndarray,
        std: np.ndarray,
        axis: int,
    ) -> np.ndarray | torch.Tensor:
        if isinstance(x, torch.Tensor):
            if not x.is_floating_point():
                x = x.to(torch.float32)
            norm_axis = axis % x.ndim
            if x.shape[norm_axis] != mean.shape[0]:
                raise ValueError(
                    f"Dimensione lungo asse {axis} ({x.shape[norm_axis]}) "
                    f"!= dimensione scaler ({mean.shape[0]})."
                )
            m = self._reshape_stats_torch(mean, x, norm_axis)
            s = self._reshape_stats_torch(std, x, norm_axis)
            return torch.arcsinh((x - m) / s)

        arr = np.asarray(x)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        norm_axis = axis % arr.ndim
        if arr.shape[norm_axis] != mean.shape[0]:
            raise ValueError(
                f"Dimensione lungo asse {axis} ({arr.shape[norm_axis]}) "
                f"!= dimensione scaler ({mean.shape[0]})."
            )
        m = self._reshape_stats_np(mean, arr.ndim, norm_axis, arr.dtype)
        s = self._reshape_stats_np(std, arr.ndim, norm_axis, arr.dtype)
        return np.arcsinh((arr - m) / s)

    @overload
    def _apply_inverse(
        self,
        y: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        axis: int,
    ) -> np.ndarray: ...

    @overload
    def _apply_inverse(
        self,
        y: torch.Tensor,
        mean: np.ndarray,
        std: np.ndarray,
        axis: int,
    ) -> torch.Tensor: ...

    def _apply_inverse(
        self,
        y: np.ndarray | torch.Tensor,
        mean: np.ndarray,
        std: np.ndarray,
        axis: int,
    ) -> np.ndarray | torch.Tensor:
        if isinstance(y, torch.Tensor):
            if not y.is_floating_point():
                y = y.to(torch.float32)
            norm_axis = axis % y.ndim
            if y.shape[norm_axis] != mean.shape[0]:
                raise ValueError(
                    f"Dimensione lungo asse {axis} ({y.shape[norm_axis]}) "
                    f"!= dimensione scaler ({mean.shape[0]})."
                )
            m = self._reshape_stats_torch(mean, y, norm_axis)
            s = self._reshape_stats_torch(std, y, norm_axis)
            return torch.sinh(y) * s + m

        arr = np.asarray(y)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32)
        norm_axis = axis % arr.ndim
        if arr.shape[norm_axis] != mean.shape[0]:
            raise ValueError(
                f"Dimensione lungo asse {axis} ({arr.shape[norm_axis]}) "
                f"!= dimensione scaler ({mean.shape[0]})."
            )
        m = self._reshape_stats_np(mean, arr.ndim, norm_axis, arr.dtype)
        s = self._reshape_stats_np(std, arr.ndim, norm_axis, arr.dtype)
        return np.sinh(arr) * s + m

    # ------------------------------------------------------------------
    # API pubblica: feature, target, predizioni
    # ------------------------------------------------------------------

    def transform_features(
        self,
        x: ArrayLike,
        *,
        feature_indices: Sequence[int] | None = None,
        axis: int = -1,
    ) -> ArrayLike:
        """Applica `standardization_arcsinh` alle feature (`(..., F)`)."""
        mean, std = self._select_feature_stats(feature_indices)
        return self._apply_forward(x, mean, std, axis=axis)  # type: ignore[return-value]

    def inverse_transform_features(
        self,
        y: ArrayLike,
        *,
        feature_indices: Sequence[int] | None = None,
        axis: int = -1,
    ) -> ArrayLike:
        """Inverte `standardization_arcsinh` sulle feature (`(..., F)`)."""
        mean, std = self._select_feature_stats(feature_indices)
        return self._apply_inverse(y, mean, std, axis=axis)  # type: ignore[return-value]

    def _select_domain_stats(
        self,
        domain_names: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        missing = [name for name in domain_names if name not in self.domain_mean]
        if missing:
            raise ValueError(
                f"Statistiche scaler mancanti per feature di dominio: {missing}. "
                f"Disponibili: {sorted(self.domain_mean)}."
            )
        mean = np.asarray([self.domain_mean[name] for name in domain_names], dtype=np.float64)
        std = np.asarray([self.domain_std[name] for name in domain_names], dtype=np.float64)
        return mean, std

    def transform_domain_features(
        self,
        x: ArrayLike,
        domain_names: Sequence[str],
        *,
        axis: int = -1,
    ) -> ArrayLike:
        """Applica `standardization_arcsinh` alle feature di dominio (`(..., K)`)."""
        mean, std = self._select_domain_stats(domain_names)
        return self._apply_forward(x, mean, std, axis=axis)  # type: ignore[return-value]

    def inverse_transform_domain_features(
        self,
        y: ArrayLike,
        domain_names: Sequence[str],
        *,
        axis: int = -1,
    ) -> ArrayLike:
        """Inverte `standardization_arcsinh` sulle feature di dominio (`(..., K)`)."""
        mean, std = self._select_domain_stats(domain_names)
        return self._apply_inverse(y, mean, std, axis=axis)  # type: ignore[return-value]

    def transform_targets(
        self,
        y: ArrayLike,
        *,
        axis: int = -1,
    ) -> ArrayLike:
        """Applica `standardization_arcsinh` ai target o a `last_obs` (`(..., 3)`)."""
        return self._apply_forward(y, self.target_mean, self.target_std, axis=axis)  # type: ignore[return-value]

    def inverse_transform_targets(
        self,
        y: ArrayLike,
        *,
        axis: int = -1,
    ) -> ArrayLike:
        """Inverte `standardization_arcsinh` sui target (`(..., 3)`)."""
        return self._apply_inverse(y, self.target_mean, self.target_std, axis=axis)  # type: ignore[return-value]

    def inverse_transform_predictions(self, preds: ArrayLike) -> ArrayLike:
        """Inverte `standardization_arcsinh` sulle predizioni `(B, H=3, C=3, Q=3)`.

        L'asse degli indici vegetativi `C=3` nelle predizioni è `-2` (mentre `-1`
        è l'asse dei quantili `[0.1, 0.5, 0.9]`).
        """
        if preds.ndim < 2 or preds.shape[-2] != N_TARGETS:
            raise ValueError(
                f"Atteso tensore predizioni con asse -2 pari a {N_TARGETS} "
                f"(es. (B, 3, 3, 3)), trovata shape {tuple(preds.shape)}."
            )
        return self._apply_inverse(preds, self.target_mean, self.target_std, axis=-2)  # type: ignore[return-value]


# =============================================================================
# 2. Split Train / Validation (per area bilanciato su campioni e climi, o random)
# =============================================================================


@dataclass(frozen=True)
class AreaInfo:
    """Metadati aggregati di una singola area geografica nello split di train."""

    area: str
    n_samples: int
    climate_counts: dict[str, int]
    global_offset: int | None = None

    @property
    def dominant_climate(self) -> str:
        if not self.climate_counts:
            return "unknown"
        return max(self.climate_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


@dataclass(frozen=True)
class TrainValSplit:
    """Risultato dello split train/val, pronto per istanziare i Dataset."""

    mode: str  # "area" | "random"
    seed: int
    target_val_fraction: float
    balance_climate: bool
    train_areas: tuple[str, ...]
    val_areas: tuple[str, ...]
    n_train: int
    n_val: int
    train_climate_counts: dict[str, int]
    val_climate_counts: dict[str, int]
    # Indici globali (popolati solo quando mode == "random"; None quando mode == "area")
    train_indices: np.ndarray | None = None
    val_indices: np.ndarray | None = None

    @property
    def total_samples(self) -> int:
        return self.n_train + self.n_val

    @property
    def val_fraction_actual(self) -> float:
        return self.n_val / self.total_samples if self.total_samples > 0 else 0.0

    def summary(self) -> str:
        """Restituisce un riepilogo leggibile dello split e del bilanciamento climatico."""
        lines = [
            f"Train/Val split (mode={self.mode}, balance_climate={self.balance_climate}, seed={self.seed})",
            f"  Campioni: train={self.n_train:,} ({100 * (1 - self.val_fraction_actual):.2f}%), "
            f"val={self.n_val:,} ({100 * self.val_fraction_actual:.2f}%, target={100 * self.target_val_fraction:.1f}%)",
        ]
        if self.mode == "area":
            lines.append(
                f"  Aree:     train={len(self.train_areas)}, val={len(self.val_areas)} "
                f"(val_areas={list(self.val_areas)})"
            )
        all_climates = sorted(
            set(self.train_climate_counts) | set(self.val_climate_counts),
            key=lambda c: -(self.train_climate_counts.get(c, 0) + self.val_climate_counts.get(c, 0)),
        )
        lines.append("  Climi (train / val / %val):")
        for c in all_climates:
            tr = self.train_climate_counts.get(c, 0)
            va = self.val_climate_counts.get(c, 0)
            tot = tr + va
            pct = 100.0 * va / tot if tot > 0 else 0.0
            lines.append(f"    {c:<8s}: {tr:6d} / {va:6d} ({pct:5.2f}%)")
        return "\n".join(lines)


def load_area_list(path: str | Path) -> tuple[str, ...]:
    """Carica un elenco di nomi di area da un file di testo (ignora righe vuote e commenti `#`)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"File elenco aree non trovato: {file_path}")
    areas: list[str] = []
    seen: set[str] = set()
    with open(file_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if line not in seen:
                seen.add(line)
                areas.append(line)
    if not areas:
        raise ValueError(f"Il file elenco aree '{file_path}' non contiene alcuna area valida.")
    return tuple(areas)


def resolve_train_areas(
    cfg: Mapping[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
) -> tuple[str, ...] | None:
    """Risolve l'eventuale filtro di aree per il solo split di train da `config.yaml`."""
    data_cfg = cfg.get("data") or {}
    train_areas = data_cfg.get("train_areas")
    train_areas_file = data_cfg.get("train_areas_file")
    if train_areas is not None and train_areas_file is not None:
        raise ValueError("Specificare solo uno tra `data.train_areas` e `data.train_areas_file`, non entrambi.")
    if train_areas is not None:
        areas = tuple(dict.fromkeys(str(a).strip() for a in train_areas if str(a).strip()))
        if not areas:
            raise ValueError("`data.train_areas` non può essere vuoto.")
        return areas
    if train_areas_file is not None:
        raw_path = Path(str(train_areas_file))
        resolved = raw_path if raw_path.is_absolute() else Path(project_root) / raw_path
        return load_area_list(resolved)
    return None


def collect_area_infos(
    split_dir: str | Path,
    *,
    allowed_areas: Sequence[str] | None = None,
) -> list[AreaInfo]:
    """Legge i file `<area>.json` di uno split e raccoglie conteggi per area e clima."""
    split_path = Path(split_dir)
    if not split_path.is_dir():
        raise FileNotFoundError(f"Cartella split non trovata: {split_path}")

    json_files = sorted(p for p in split_path.glob("*.json") if p.name != "scaler.json")
    if not json_files:
        raise ValueError(f"Nessun file metadati <area>.json trovato in {split_path}")

    allowed_set = set(allowed_areas) if allowed_areas is not None else None
    if allowed_set is not None:
        available = {jf.stem for jf in json_files}
        missing = sorted(allowed_set - available)
        if missing:
            raise ValueError(f"Aree richieste non presenti in {split_path}: {missing}")

    infos: list[AreaInfo] = []
    global_cursor = 0
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            meta = json.load(f)
        records = meta.get("metadata_records", [])
        n_samples = len(records)
        if allowed_set is None or jf.stem in allowed_set:
            clim_counts = dict(Counter(str(r.get("climate", "unknown")) for r in records))
            infos.append(
                AreaInfo(
                    area=jf.stem,
                    n_samples=n_samples,
                    climate_counts=clim_counts,
                    global_offset=global_cursor,
                )
            )
        global_cursor += n_samples
    return infos


def split_areas_balanced(
    area_infos: Sequence[AreaInfo],
    *,
    val_fraction: float = 0.20,
    balance_climate: bool = True,
    seed: int = 42,
    n_restarts: int = 24,
) -> TrainValSplit:
    """Divide le aree geografiche in `train` e `val` senza overlap.

    Quando `balance_climate=True`, ottimizza congiuntamente:
    1. aderenza della frazione complessiva di campioni a `val_fraction`;
    2. aderenza della frazione di validazione per ciascuna classe di Köppen
       (sia pesata per volume della classe sia uniforme sulle classi presenti
       in almeno 2 aree);
    3. vincolo rigido: nessuna classe climatica presente nel dataset viene mai
       azzerata nel `train` (es. classi con una sola area restano sempre in `train`).

    L'ottimizzazione usa `n_restarts` inizializzazioni greedy randomizzate (con
    `seed` deterministico) seguite da ricerca locale 1-opt (flip) e 2-opt (swap).
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction deve essere in (0, 1), trovato {val_fraction}.")
    if len(area_infos) < 2:
        raise ValueError("Servono almeno 2 aree per eseguire uno split per area.")

    areas = sorted(area_infos, key=lambda a: a.area)
    n_areas = len(areas)

    # Costruisce matrice (n_areas, n_climates) dei conteggi climatici
    climates = sorted({c for a in areas for c in a.climate_counts})
    clim_to_idx = {c: i for i, c in enumerate(climates)}
    n_clim = len(climates)

    sample_counts = np.array([a.n_samples for a in areas], dtype=np.int64)
    total_samples = int(sample_counts.sum())
    if total_samples == 0:
        raise ValueError("Totale campioni pari a 0.")

    clim_matrix = np.zeros((n_areas, n_clim), dtype=np.int64)
    for i, a in enumerate(areas):
        for c, cnt in a.climate_counts.items():
            clim_matrix[i, clim_to_idx[c]] = cnt

    total_clim = clim_matrix.sum(axis=0)  # (n_clim,)
    areas_per_clim = (clim_matrix > 0).sum(axis=0)  # (n_clim,)
    multi_area_clim_mask = areas_per_clim >= 2
    clim_weights = total_clim / float(total_samples)
    n_multi_clim = int(multi_area_clim_mask.sum())

    # Aree bloccate in train: contengono l'unica occorrenza di una classe climatica
    locked_train = np.zeros(n_areas, dtype=bool)
    if balance_climate:
        for k in range(n_clim):
            if areas_per_clim[k] == 1:
                locked_train |= clim_matrix[:, k] > 0

    def is_valid_state(val_mask: np.ndarray, val_clim: np.ndarray) -> bool:
        n_val_areas = int(val_mask.sum())
        if n_val_areas == 0 or n_val_areas == n_areas:
            return False
        if balance_climate:
            # Nessun clima può scomparire dal train
            if np.any((total_clim - val_clim) <= 0):
                return False
        return True

    def objective(val_samples: int, val_clim: np.ndarray) -> float:
        total_err = (val_samples / float(total_samples) - val_fraction) ** 2
        if not balance_climate or n_clim == 0:
            return total_err

        clim_fracs = val_clim / np.maximum(total_clim, 1)
        clim_sq_err = (clim_fracs - val_fraction) ** 2
        weighted_clim_err = float(np.sum(clim_weights * clim_sq_err))
        if n_multi_clim > 0:
            uniform_clim_err = float(np.mean(clim_sq_err[multi_area_clim_mask]))
        else:
            uniform_clim_err = 0.0
        # Pesi calibrati: forte aderenza al target globale + bilanciamento classi principali e minori
        return 10.0 * total_err + 4.0 * weighted_clim_err + 1.0 * uniform_clim_err

    rng = np.random.default_rng(seed)
    eligible = np.where(~locked_train)[0]
    if len(eligible) == 0:
        raise ValueError("Tutte le aree sono bloccate in train: impossibile creare uno split.")

    best_mask: np.ndarray | None = None
    best_score = float("inf")

    for restart in range(max(1, n_restarts)):
        val_mask = np.zeros(n_areas, dtype=bool)
        val_samples = 0
        val_clim = np.zeros(n_clim, dtype=np.int64)

        # Inizializzazione greedy: primo restart ordinato per dimensione decrescente,
        # successivi con permutazione casuale controllata dal seed
        if restart == 0:
            order = eligible[np.argsort(-sample_counts[eligible], kind="mergesort")]
        else:
            order = rng.permutation(eligible)

        cur_score = objective(val_samples, val_clim)
        for idx in order:
            new_samples = val_samples + int(sample_counts[idx])
            new_clim = val_clim + clim_matrix[idx]
            if balance_climate and np.any((total_clim - new_clim) <= 0):
                continue
            new_score = objective(new_samples, new_clim)
            if new_score < cur_score or int(val_mask.sum()) == 0:
                val_mask[idx] = True
                val_samples = new_samples
                val_clim = new_clim
                cur_score = new_score

        # Ricerca locale 1-opt (flip singolo) e 2-opt (swap train <-> val)
        improved = True
        while improved:
            improved = False

            # 1-opt: aggiungi o rimuovi una singola area
            best_flip = -1
            best_flip_score = cur_score - 1e-12
            for idx in eligible:
                if val_mask[idx]:
                    if int(val_mask.sum()) <= 1:
                        continue
                    cand_samples = val_samples - int(sample_counts[idx])
                    cand_clim = val_clim - clim_matrix[idx]
                else:
                    if int(val_mask.sum()) >= n_areas - 1:
                        continue
                    cand_samples = val_samples + int(sample_counts[idx])
                    cand_clim = val_clim + clim_matrix[idx]
                    if balance_climate and np.any((total_clim - cand_clim) <= 0):
                        continue
                s = objective(cand_samples, cand_clim)
                if s < best_flip_score:
                    best_flip_score = s
                    best_flip = int(idx)

            if best_flip != -1:
                if val_mask[best_flip]:
                    val_mask[best_flip] = False
                    val_samples -= int(sample_counts[best_flip])
                    val_clim -= clim_matrix[best_flip]
                else:
                    val_mask[best_flip] = True
                    val_samples += int(sample_counts[best_flip])
                    val_clim += clim_matrix[best_flip]
                cur_score = best_flip_score
                improved = True
                continue

            # 2-opt: scambia un'area in train con una in val
            val_indices = np.where(val_mask)[0]
            train_indices = np.where((~val_mask) & (~locked_train))[0]
            best_swap: tuple[int, int] | None = None
            best_swap_score = cur_score - 1e-12

            for i_val in val_indices:
                base_samples = val_samples - int(sample_counts[i_val])
                base_clim = val_clim - clim_matrix[i_val]
                for i_tr in train_indices:
                    cand_samples = base_samples + int(sample_counts[i_tr])
                    cand_clim = base_clim + clim_matrix[i_tr]
                    if balance_climate and np.any((total_clim - cand_clim) <= 0):
                        continue
                    s = objective(cand_samples, cand_clim)
                    if s < best_swap_score:
                        best_swap_score = s
                        best_swap = (int(i_val), int(i_tr))

            if best_swap is not None:
                i_val, i_tr = best_swap
                val_mask[i_val] = False
                val_mask[i_tr] = True
                val_samples = val_samples - int(sample_counts[i_val]) + int(sample_counts[i_tr])
                val_clim = val_clim - clim_matrix[i_val] + clim_matrix[i_tr]
                cur_score = best_swap_score
                improved = True

        if is_valid_state(val_mask, val_clim) and cur_score < best_score:
            best_score = cur_score
            best_mask = val_mask.copy()

    if best_mask is None:
        raise RuntimeError("Impossibile trovare uno split train/val valido per le aree fornite.")

    train_areas = tuple(areas[i].area for i in range(n_areas) if not best_mask[i])
    val_areas = tuple(areas[i].area for i in range(n_areas) if best_mask[i])

    train_clim_vec = clim_matrix[~best_mask].sum(axis=0)
    val_clim_vec = clim_matrix[best_mask].sum(axis=0)

    train_climate_counts = {
        climates[k]: int(train_clim_vec[k]) for k in range(n_clim) if train_clim_vec[k] > 0
    }
    val_climate_counts = {
        climates[k]: int(val_clim_vec[k]) for k in range(n_clim) if val_clim_vec[k] > 0
    }

    return TrainValSplit(
        mode="area",
        seed=seed,
        target_val_fraction=val_fraction,
        balance_climate=balance_climate,
        train_areas=train_areas,
        val_areas=val_areas,
        n_train=int(sample_counts[~best_mask].sum()),
        n_val=int(sample_counts[best_mask].sum()),
        train_climate_counts=train_climate_counts,
        val_climate_counts=val_climate_counts,
    )


def split_areas_kfold(
    area_infos: Sequence[AreaInfo],
    *,
    n_folds: int = 5,
    balance_climate: bool = True,
    seed: int = 42,
    n_restarts: int = 48,
) -> tuple[TrainValSplit, ...]:
    """Divide le aree geografiche in `n_folds` fold disgiunti bilanciati per campioni e climi.

    A differenza di `split_areas_balanced` (singolo holdout), ogni area compare
    esattamente una volta in validazione e `(n_folds - 1)` volte in training,
    incluse le classi climatiche con una sola area (es. `Dfa` = `34TFP`), che
    vengono tenute fuori da 1 solo fold invece che bloccate sempre in train.

    Vincoli rigidi di validità:
    - ogni fold ha almeno 1 area in validazione e almeno 1 in training;
    - con `balance_climate=True`, nessuna classe climatica con `>= 2` aree può
      concentrarsi tutta in un singolo fold (resta presente in ogni fold di train).
    """
    k_folds = int(n_folds)
    if k_folds < 2:
        raise ValueError(f"n_folds deve essere >= 2, trovato {n_folds}.")
    if len(area_infos) < k_folds:
        raise ValueError(
            f"Servono almeno {k_folds} aree per {k_folds}-fold CV, trovate {len(area_infos)}."
        )

    areas = sorted(area_infos, key=lambda a: a.area)
    n_areas = len(areas)

    climates = sorted({c for a in areas for c in a.climate_counts})
    clim_to_idx = {c: i for i, c in enumerate(climates)}
    n_clim = len(climates)

    sample_counts = np.array([a.n_samples for a in areas], dtype=np.int64)
    total_samples = int(sample_counts.sum())
    if total_samples == 0:
        raise ValueError("Totale campioni pari a 0.")

    clim_matrix = np.zeros((n_areas, n_clim), dtype=np.int64)
    for i, a in enumerate(areas):
        for c, cnt in a.climate_counts.items():
            clim_matrix[i, clim_to_idx[c]] = cnt

    total_clim = clim_matrix.sum(axis=0)  # (n_clim,)
    areas_per_clim = (clim_matrix > 0).sum(axis=0)  # (n_clim,)
    multi_area_clim_mask = areas_per_clim >= 2
    clim_weights = total_clim / float(total_samples)
    n_multi_clim = int(multi_area_clim_mask.sum())

    target_frac = 1.0 / float(k_folds)
    target_areas_per_fold = float(n_areas) / float(k_folds)

    def _is_valid_assignment(fold_areas: np.ndarray, fold_clim: np.ndarray) -> bool:
        if np.any(fold_areas <= 0) or np.any(fold_areas >= n_areas):
            return False
        if balance_climate and n_multi_clim > 0:
            # Ogni clima presente in >= 2 aree deve restare presente nel train di ogni fold.
            rem_clim = total_clim[None, multi_area_clim_mask] - fold_clim[:, multi_area_clim_mask]
            if np.any(rem_clim <= 0):
                return False
        return True

    def _objective(
        fold_samples: np.ndarray,
        fold_areas: np.ndarray,
        fold_clim: np.ndarray,
    ) -> float:
        total_err = float(np.mean((fold_samples / float(total_samples) - target_frac) ** 2))
        area_count_err = float(np.mean(((fold_areas - target_areas_per_fold) / max(target_areas_per_fold, 1.0)) ** 2))
        if not balance_climate or n_clim == 0:
            return 10.0 * total_err + 0.05 * area_count_err

        clim_fracs = fold_clim / np.maximum(total_clim[None, :], 1)  # (K, n_clim)
        clim_sq_err = np.mean((clim_fracs - target_frac) ** 2, axis=0)  # (n_clim,)
        weighted_clim_err = float(np.sum(clim_weights * clim_sq_err))
        if n_multi_clim > 0:
            uniform_clim_err = float(np.mean(clim_sq_err[multi_area_clim_mask]))
        else:
            uniform_clim_err = 0.0
        return 10.0 * total_err + 4.0 * weighted_clim_err + 1.0 * uniform_clim_err + 0.05 * area_count_err

    def _violates_multi_climate(fold_clim: np.ndarray) -> bool:
        if not balance_climate or n_multi_clim == 0:
            return False
        rem_clim = total_clim[None, multi_area_clim_mask] - fold_clim[:, multi_area_clim_mask]
        return bool(np.any(rem_clim <= 0))

    rng = np.random.default_rng(seed)
    best_assign: np.ndarray | None = None
    best_score = float("inf")

    for restart in range(max(1, n_restarts)):
        assign = np.full(n_areas, -1, dtype=np.int64)
        fold_samples = np.zeros(k_folds, dtype=np.int64)
        fold_areas = np.zeros(k_folds, dtype=np.int64)
        fold_clim = np.zeros((k_folds, n_clim), dtype=np.int64)

        if restart == 0:
            order = np.argsort(-sample_counts, kind="mergesort")
        else:
            order = rng.permutation(n_areas)

        # Inizializzazione greedy: assegna ciascuna area al fold valido con obiettivo minimo.
        for pos_idx, idx in enumerate(order):
            s_i = int(sample_counts[idx])
            c_i = clim_matrix[idx]

            # Preferisce fold vuoti finché ne restano (garantisce almeno 1 area per fold).
            empty_folds = np.flatnonzero(fold_areas == 0)
            remaining_items = n_areas - pos_idx
            cand_folds = empty_folds if remaining_items <= len(empty_folds) else np.arange(k_folds)

            best_f = -1
            best_cand_score = float("inf")
            for f in cand_folds:
                fold_samples[f] += s_i
                fold_areas[f] += 1
                fold_clim[f] += c_i
                if not _violates_multi_climate(fold_clim):
                    sc = _objective(fold_samples, fold_areas, fold_clim)
                    if sc < best_cand_score:
                        best_cand_score = sc
                        best_f = int(f)
                fold_samples[f] -= s_i
                fold_areas[f] -= 1
                fold_clim[f] -= c_i

            if best_f == -1:
                # Fallback se il vincolo multi-clima fosse temporaneamente stretto in greedy
                best_f = int(np.argmin(fold_samples[cand_folds]))
                best_f = int(cand_folds[best_f])

            assign[idx] = best_f
            fold_samples[best_f] += s_i
            fold_areas[best_f] += 1
            fold_clim[best_f] += c_i

        cur_score = _objective(fold_samples, fold_areas, fold_clim)

        # Ricerca locale 1-opt (sposta area i da fold a a fold b) e 2-opt (scambia i e j).
        improved = True
        while improved:
            improved = False

            best_move: tuple[int, int, int] | None = None
            best_move_score = cur_score - 1e-12
            for idx in range(n_areas):
                fa = int(assign[idx])
                if fold_areas[fa] <= 1:
                    continue
                s_i = int(sample_counts[idx])
                c_i = clim_matrix[idx]

                fold_samples[fa] -= s_i
                fold_areas[fa] -= 1
                fold_clim[fa] -= c_i
                for fb in range(k_folds):
                    if fb == fa:
                        continue
                    fold_samples[fb] += s_i
                    fold_areas[fb] += 1
                    fold_clim[fb] += c_i
                    if not _violates_multi_climate(fold_clim):
                        sc = _objective(fold_samples, fold_areas, fold_clim)
                        if sc < best_move_score:
                            best_move_score = sc
                            best_move = (idx, fa, fb)
                    fold_samples[fb] -= s_i
                    fold_areas[fb] -= 1
                    fold_clim[fb] -= c_i
                fold_samples[fa] += s_i
                fold_areas[fa] += 1
                fold_clim[fa] += c_i

            if best_move is not None:
                idx, fa, fb = best_move
                s_i = int(sample_counts[idx])
                c_i = clim_matrix[idx]
                assign[idx] = fb
                fold_samples[fa] -= s_i
                fold_areas[fa] -= 1
                fold_clim[fa] -= c_i
                fold_samples[fb] += s_i
                fold_areas[fb] += 1
                fold_clim[fb] += c_i
                cur_score = best_move_score
                improved = True
                continue

            best_swap: tuple[int, int] | None = None
            best_swap_score = cur_score - 1e-12
            for i in range(n_areas):
                fa = int(assign[i])
                s_i = int(sample_counts[i])
                c_i = clim_matrix[i]
                for j in range(i + 1, n_areas):
                    fb = int(assign[j])
                    if fb == fa:
                        continue
                    s_j = int(sample_counts[j])
                    c_j = clim_matrix[j]

                    fold_samples[fa] += s_j - s_i
                    fold_samples[fb] += s_i - s_j
                    fold_clim[fa] += c_j - c_i
                    fold_clim[fb] += c_i - c_j
                    if not _violates_multi_climate(fold_clim):
                        sc = _objective(fold_samples, fold_areas, fold_clim)
                        if sc < best_swap_score:
                            best_swap_score = sc
                            best_swap = (i, j)
                    fold_samples[fa] += s_i - s_j
                    fold_samples[fb] += s_j - s_i
                    fold_clim[fa] += c_i - c_j
                    fold_clim[fb] += c_j - c_i

            if best_swap is not None:
                i, j = best_swap
                fa, fb = int(assign[i]), int(assign[j])
                s_i, s_j = int(sample_counts[i]), int(sample_counts[j])
                c_i, c_j = clim_matrix[i], clim_matrix[j]
                assign[i] = fb
                assign[j] = fa
                fold_samples[fa] += s_j - s_i
                fold_samples[fb] += s_i - s_j
                fold_clim[fa] += c_j - c_i
                fold_clim[fb] += c_i - c_j
                cur_score = best_swap_score
                improved = True

        if _is_valid_assignment(fold_areas, fold_clim) and cur_score < best_score:
            best_score = cur_score
            best_assign = assign.copy()

    if best_assign is None:
        raise RuntimeError(
            f"Impossibile trovare uno split {k_folds}-fold valido per le {n_areas} aree fornite."
        )

    # Ordina i fold in modo canonico rispetto al nome minimo dell'area di validazione.
    fold_groups = [
        [i for i in range(n_areas) if best_assign[i] == f] for f in range(k_folds)
    ]
    fold_groups.sort(key=lambda idxs: areas[idxs[0]].area)

    splits: list[TrainValSplit] = []
    for val_idxs in fold_groups:
        val_set = set(val_idxs)
        train_areas = tuple(areas[i].area for i in range(n_areas) if i not in val_set)
        val_areas = tuple(areas[i].area for i in val_idxs)

        val_mask = np.zeros(n_areas, dtype=bool)
        val_mask[val_idxs] = True
        train_clim_vec = clim_matrix[~val_mask].sum(axis=0)
        val_clim_vec = clim_matrix[val_mask].sum(axis=0)

        train_climate_counts = {
            climates[k]: int(train_clim_vec[k]) for k in range(n_clim) if train_clim_vec[k] > 0
        }
        val_climate_counts = {
            climates[k]: int(val_clim_vec[k]) for k in range(n_clim) if val_clim_vec[k] > 0
        }

        splits.append(
            TrainValSplit(
                mode="area",
                seed=seed,
                target_val_fraction=target_frac,
                balance_climate=balance_climate,
                train_areas=train_areas,
                val_areas=val_areas,
                n_train=int(sample_counts[~val_mask].sum()),
                n_val=int(sample_counts[val_mask].sum()),
                train_climate_counts=train_climate_counts,
                val_climate_counts=val_climate_counts,
            )
        )
    return tuple(splits)


def split_samples_random(
    area_infos: Sequence[AreaInfo],
    *,
    val_fraction: float = 0.20,
    seed: int = 42,
) -> TrainValSplit:
    """Split casuale deterministico a livello di campione (`val_split_by: "random"`)."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction deve essere in (0, 1), trovato {val_fraction}.")

    areas = sorted(area_infos, key=lambda a: a.area)
    total_samples = sum(a.n_samples for a in areas)
    if total_samples < 2:
        raise ValueError("Servono almeno 2 campioni per eseguire uno split random.")

    if all(a.global_offset is not None for a in areas):
        candidate_indices = np.concatenate(
            [
                np.arange(int(a.global_offset), int(a.global_offset) + a.n_samples, dtype=np.int64)
                for a in areas
                if a.n_samples > 0
            ]
        )
    else:
        candidate_indices = np.arange(total_samples, dtype=np.int64)

    n_val = max(1, min(total_samples - 1, int(round(total_samples * val_fraction))))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_samples)
    val_pos = np.sort(perm[:n_val])
    train_pos = np.sort(perm[n_val:])
    val_indices = np.sort(candidate_indices[val_pos])
    train_indices = np.sort(candidate_indices[train_pos])

    # Stima esatta dei climi se ciascuna area ha un solo clima, altrimenti conteggio totale
    all_areas = tuple(a.area for a in areas)
    sample_climates: list[str] = []
    for a in areas:
        if len(a.climate_counts) == 1:
            c = next(iter(a.climate_counts))
            sample_climates.extend([c] * a.n_samples)
        else:
            for c, cnt in sorted(a.climate_counts.items()):
                sample_climates.extend([c] * cnt)

    train_clim = dict(Counter(sample_climates[i] for i in train_pos))
    val_clim = dict(Counter(sample_climates[i] for i in val_pos))

    return TrainValSplit(
        mode="random",
        seed=seed,
        target_val_fraction=val_fraction,
        balance_climate=False,
        train_areas=all_areas,
        val_areas=all_areas,
        n_train=len(train_indices),
        n_val=len(val_indices),
        train_climate_counts=train_clim,
        val_climate_counts=val_clim,
        train_indices=train_indices,
        val_indices=val_indices,
    )


def _load_filtered_area_infos(
    cfg: Mapping[str, Any],
    *,
    area_infos: Sequence[AreaInfo] | None = None,
    project_root: Path = PROJECT_ROOT,
) -> list[AreaInfo]:
    """Carica o filtra le informazioni per area sul solo split di train ufficiale."""
    data_cfg = cfg["data"]
    allowed_areas = resolve_train_areas(cfg, project_root=project_root)

    if area_infos is None:
        train_dir = Path(project_root) / data_cfg["root"] / data_cfg["splits"]["train"]
        return collect_area_infos(train_dir, allowed_areas=allowed_areas)

    if allowed_areas is not None:
        allowed_set = set(allowed_areas)
        available = {a.area for a in area_infos}
        missing = sorted(allowed_set - available)
        if missing:
            raise ValueError(f"Aree richieste non presenti in area_infos: {missing}")
        return [a for a in area_infos if a.area in allowed_set]
    return list(area_infos)


def make_kfold_splits(
    cfg: Mapping[str, Any] | None = None,
    *,
    n_folds: int | None = None,
    area_infos: Sequence[AreaInfo] | None = None,
    project_root: Path = PROJECT_ROOT,
) -> tuple[TrainValSplit, ...]:
    """Costruisce la partizione K-fold geografica per area leggendo i parametri da `config.yaml`."""
    if cfg is None:
        cfg = load_config()

    data_cfg = cfg["data"]
    val_split_by = str(data_cfg.get("val_split_by", "area")).lower()
    if val_split_by != "area":
        raise ValueError(
            f"La validazione K-fold supporta solo val_split_by='area', trovato '{val_split_by}'."
        )
    raw_val_seed = data_cfg.get("val_split_seed")
    seed = int(raw_val_seed) if raw_val_seed is not None else int(cfg.get("seed", 42))
    val_balance_climate = bool(data_cfg.get("val_balance_climate", True))
    raw_n_folds = n_folds if n_folds is not None else data_cfg.get("val_n_folds", 5)
    k_folds = int(raw_n_folds)

    filtered_infos = _load_filtered_area_infos(cfg, area_infos=area_infos, project_root=project_root)
    return split_areas_kfold(
        filtered_infos,
        n_folds=k_folds,
        balance_climate=val_balance_climate,
        seed=seed,
    )


def make_train_val_split(
    cfg: Mapping[str, Any] | None = None,
    *,
    area_infos: Sequence[AreaInfo] | None = None,
    project_root: Path = PROJECT_ROOT,
) -> TrainValSplit:
    """Costruisce lo split train/val leggendo i parametri da `config.yaml`."""
    if cfg is None:
        cfg = load_config()

    data_cfg = cfg["data"]
    raw_val_seed = data_cfg.get("val_split_seed")
    seed = int(raw_val_seed) if raw_val_seed is not None else int(cfg.get("seed", 42))
    val_fraction = float(data_cfg.get("val_fraction", 0.20))
    val_split_by = str(data_cfg.get("val_split_by", "area")).lower()
    val_balance_climate = bool(data_cfg.get("val_balance_climate", True))

    raw_n_folds = data_cfg.get("val_n_folds")
    raw_fold = data_cfg.get("val_fold")
    if (raw_n_folds is None) != (raw_fold is None):
        raise ValueError(
            "Specificare entrambi `data.val_n_folds` e `data.val_fold` oppure lasciarli entrambi null."
        )

    filtered_infos = _load_filtered_area_infos(cfg, area_infos=area_infos, project_root=project_root)

    if raw_n_folds is not None and raw_fold is not None:
        if val_split_by != "area":
            raise ValueError(
                f"La modalità K-fold richiede val_split_by='area', trovato '{val_split_by}'."
            )
        k_folds = int(raw_n_folds)
        fold_idx = int(raw_fold)
        if k_folds < 2:
            raise ValueError(f"data.val_n_folds deve essere >= 2, trovato {k_folds}.")
        if fold_idx < 0 or fold_idx >= k_folds:
            raise ValueError(
                f"data.val_fold deve essere in [0, {k_folds - 1}], trovato {fold_idx}."
            )
        return split_areas_kfold(
            filtered_infos,
            n_folds=k_folds,
            balance_climate=val_balance_climate,
            seed=seed,
        )[fold_idx]

    if val_split_by == "area":
        return split_areas_balanced(
            filtered_infos,
            val_fraction=val_fraction,
            balance_climate=val_balance_climate,
            seed=seed,
        )
    if val_split_by == "random":
        return split_samples_random(
            filtered_infos,
            val_fraction=val_fraction,
            seed=seed,
        )
    raise ValueError(
        f"val_split_by non riconosciuto: '{val_split_by}'. Valori ammessi: 'area', 'random'."
    )
