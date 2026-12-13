"""Audit di qualità fisica (Weather QC) sulle covariate meteorologiche E-OBS del solo split `train`.

Verifica esclusivamente le aree del `train` (nessun accesso a `id`, `ood_s`, `ood_t`)
controllando:
- valori mancanti originali (`NaN` / `mask=True`) per le 8 variabili meteo storiche;
- anomalie storiche E-OBS (valori negativi su vento/irraggiamento/pioggia, umidità
  fuori `[0, 100]`, pressione `<= 0`, `wind == 0.0`, inversioni termiche
  `T_min <= T_avg <= T_max` oltre la tolleranza);
- violazioni fisiche indotte dal rumore additivo su `future` (incluse le nubi, per
  verificare perché il clipping sulle nubi non viene applicato).

Esempio:
    python -m src.weather_qc
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ is None:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.contract import METEO_FEATURES
from src.preprocessing import (
    _COL_HUM,
    _COL_IRR,
    _COL_PRESS,
    _COL_RAIN,
    _COL_SHADOW,
    _COL_TAVG,
    _COL_THICK,
    _COL_THIN,
    _COL_TMAX,
    _COL_TMIN,
    _COL_WIND,
    apply_history_weather_qc,
    load_area_list,
)

_MISSING_COLS: tuple[tuple[str, int], ...] = tuple(
    (f"missing_{name}", idx) for idx, name in enumerate(METEO_FEATURES)
)
_CLOUD_COLS = (_COL_THICK, _COL_THIN, _COL_SHADOW)

CSV_FIELDNAMES: tuple[str, ...] = (
    "area",
    "windows",
    "hist_steps",
    "fut_steps",
    *(col_name for col_name, _ in _MISSING_COLS),
    "wind_neg",
    "wind_zero",
    "hum_neg",
    "hum_gt100",
    "irr_neg",
    "rain_neg",
    "press_le0",
    "temp_inv_gt0",
    "temp_inv_gt_tol",
    "hist_invalid_values",
    "fut_wind_neg",
    "fut_hum_neg",
    "fut_hum_gt100",
    "fut_irr_neg",
    "fut_rain_neg",
    "fut_press_le0",
    "fut_temp_inv_gt0",
    "fut_temp_inv_gt_tol",
    "fut_clouds_neg",
    "fut_clouds_gt100",
)


def _temp_inversions(values: np.ndarray, valid: np.ndarray, tol: float) -> np.ndarray:
    """Maschera booleana delle righe con almeno un'inversione termica > `tol`."""
    return (
        (valid[:, _COL_TMIN] & valid[:, _COL_TAVG] & (values[:, _COL_TMIN] > values[:, _COL_TAVG] + tol))
        | (valid[:, _COL_TAVG] & valid[:, _COL_TMAX] & (values[:, _COL_TAVG] > values[:, _COL_TMAX] + tol))
        | (valid[:, _COL_TMIN] & valid[:, _COL_TMAX] & (values[:, _COL_TMIN] > values[:, _COL_TMAX] + tol))
    )


def _audit_future_anomalies(f_cat: np.ndarray, fm_cat: np.ndarray, tol: float) -> dict[str, int]:
    valid = (~fm_cat) & np.isfinite(f_cat)
    clouds_v = valid[:, _CLOUD_COLS]
    clouds_x = f_cat[:, _CLOUD_COLS]
    return {
        "fut_wind_neg": int((valid[:, _COL_WIND] & (f_cat[:, _COL_WIND] < 0.0)).sum()),
        "fut_hum_neg": int((valid[:, _COL_HUM] & (f_cat[:, _COL_HUM] < 0.0)).sum()),
        "fut_hum_gt100": int((valid[:, _COL_HUM] & (f_cat[:, _COL_HUM] > 100.0)).sum()),
        "fut_irr_neg": int((valid[:, _COL_IRR] & (f_cat[:, _COL_IRR] < 0.0)).sum()),
        "fut_rain_neg": int((valid[:, _COL_RAIN] & (f_cat[:, _COL_RAIN] < 0.0)).sum()),
        "fut_press_le0": int((valid[:, _COL_PRESS] & (f_cat[:, _COL_PRESS] <= 0.0)).sum()),
        "fut_temp_inv_gt0": int(_temp_inversions(f_cat, valid, 0.0).sum()),
        "fut_temp_inv_gt_tol": int(_temp_inversions(f_cat, valid, tol).sum()),
        "fut_clouds_neg": int((clouds_v & (clouds_x < 0.0)).sum()),
        "fut_clouds_gt100": int((clouds_v & (clouds_x > 100.0)).sum()),
    }


def _collect_inversion_examples(
    area: str,
    histories: np.ndarray,
    history_masks: np.ndarray,
    timestamps: np.ndarray | None,
    tol: float,
    seen_pairs: set[tuple[str, str]],
    examples: list[dict[str, Any]],
    max_examples: int,
) -> None:
    """Raccoglie esempi deduplicati `(area, date)` di inversioni termiche storiche > `tol`."""
    if len(examples) >= max_examples:
        return
    for w_idx in range(len(histories)):
        h = np.asarray(histories[w_idx], dtype=np.float64)
        hm = np.asarray(history_masks[w_idx], dtype=bool)
        valid = (~hm) & np.isfinite(h)
        inv = _temp_inversions(h, valid, tol)
        if not np.any(inv):
            continue
        ts_w = timestamps[w_idx] if timestamps is not None else None
        for r in np.flatnonzero(inv):
            date_str = str(ts_w[r])[:10] if ts_w is not None and r < len(ts_w) else f"w{w_idx}_r{int(r)}"
            key = (area, date_str)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            examples.append(
                {
                    "area": area,
                    "window_idx": int(w_idx),
                    "date": date_str,
                    "t_min": float(h[r, _COL_TMIN]) if valid[r, _COL_TMIN] else None,
                    "t_avg": float(h[r, _COL_TAVG]) if valid[r, _COL_TAVG] else None,
                    "t_max": float(h[r, _COL_TMAX]) if valid[r, _COL_TMAX] else None,
                }
            )
            if len(examples) >= max_examples:
                return


def audit_weather_qc(
    split_dir: str | Path,
    *,
    allowed_areas: Sequence[str] | None = None,
    temp_tolerance: float = 1.0,
    max_examples: int = 25,
) -> dict[str, Any]:
    """Esegue l'audit fisico delle covariate meteo in `split_dir` (solo train)."""
    if not np.isfinite(temp_tolerance) or temp_tolerance < 0.0:
        raise ValueError(f"temp_tolerance deve essere finito e >= 0, trovato {temp_tolerance}.")

    split_path = Path(split_dir)
    if not split_path.is_dir():
        raise FileNotFoundError(f"Cartella split non trovata: {split_path}")

    npz_files = sorted(split_path.glob("*.npz"))
    if allowed_areas is not None:
        allowed_set = set(allowed_areas)
        available = {p.stem for p in npz_files}
        missing = sorted(allowed_set - available)
        if missing:
            raise ValueError(f"Aree richieste non presenti in {split_path}: {missing}")
        npz_files = [p for p in npz_files if p.stem in allowed_set]

    if not npz_files:
        raise ValueError(f"Nessun file .npz da ispezionare in {split_path}")

    rows: list[dict[str, Any]] = []
    totals: dict[str, int] = {k: 0 for k in CSV_FIELDNAMES if k != "area"}
    examples: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    tiles_with_temp_inv: list[dict[str, Any]] = []

    for npz_path in npz_files:
        area = npz_path.stem
        with np.load(npz_path, allow_pickle=True) as d:
            h_obj = d["history"]
            hm_obj = d["history_mask"]
            f_obj = d["future"]
            fm_obj = d["future_mask"]
            hts_obj = d["history_timestamps"] if "history_timestamps" in d else None

        n_win = int(len(h_obj))
        h_cat = np.concatenate(list(h_obj), axis=0).astype(np.float64) if n_win else np.empty((0, 21), dtype=np.float64)
        hm_raw = np.concatenate(list(hm_obj), axis=0).astype(bool) if n_win else np.empty((0, 21), dtype=bool)
        f_cat = np.concatenate(list(f_obj), axis=0).astype(np.float64) if n_win else np.empty((0, 21), dtype=np.float64)
        fm_raw = np.concatenate(list(fm_obj), axis=0).astype(bool) if n_win else np.empty((0, 21), dtype=bool)

        hm_eff = hm_raw | ~np.isfinite(h_cat)
        fm_eff = fm_raw | ~np.isfinite(f_cat)
        valid_h = ~hm_eff

        _, hm_clean = apply_history_weather_qc(
            h_cat, hm_eff, temp_tolerance=temp_tolerance, temp_policy="mask_triplet"
        )
        inv_gt0 = _temp_inversions(h_cat, valid_h, 0.0)
        inv_gttol = _temp_inversions(h_cat, valid_h, float(temp_tolerance))

        if np.any(inv_gttol):
            tiles_with_temp_inv.append({"area": area, "temp_inv_gt_tol": int(inv_gttol.sum())})
            _collect_inversion_examples(
                area, h_obj, hm_obj, hts_obj, float(temp_tolerance), seen_pairs, examples, max_examples
            )

        row: dict[str, Any] = {
            "area": area,
            "windows": n_win,
            "hist_steps": int(h_cat.shape[0]),
            "fut_steps": int(f_cat.shape[0]),
            **{col_name: int(hm_eff[:, idx].sum()) for col_name, idx in _MISSING_COLS},
            "wind_neg": int((valid_h[:, _COL_WIND] & (h_cat[:, _COL_WIND] < 0.0)).sum()),
            "wind_zero": int((valid_h[:, _COL_WIND] & (h_cat[:, _COL_WIND] == 0.0)).sum()),
            "hum_neg": int((valid_h[:, _COL_HUM] & (h_cat[:, _COL_HUM] < 0.0)).sum()),
            "hum_gt100": int((valid_h[:, _COL_HUM] & (h_cat[:, _COL_HUM] > 100.0)).sum()),
            "irr_neg": int((valid_h[:, _COL_IRR] & (h_cat[:, _COL_IRR] < 0.0)).sum()),
            "rain_neg": int((valid_h[:, _COL_RAIN] & (h_cat[:, _COL_RAIN] < 0.0)).sum()),
            "press_le0": int((valid_h[:, _COL_PRESS] & (h_cat[:, _COL_PRESS] <= 0.0)).sum()),
            "temp_inv_gt0": int(inv_gt0.sum()),
            "temp_inv_gt_tol": int(inv_gttol.sum()),
            "hist_invalid_values": int((hm_clean & ~hm_eff).sum()),
            **_audit_future_anomalies(f_cat, fm_eff, float(temp_tolerance)),
        }
        rows.append(row)
        for k in totals:
            totals[k] += int(row[k])

    return {
        "split_dir": str(split_path),
        "n_areas": len(npz_files),
        "temp_tolerance": float(temp_tolerance),
        "rows": rows,
        "totals": {"area": "TOTAL", **totals},
        "tiles_with_temp_inv": tiles_with_temp_inv,
        "temp_inversion_examples": examples,
    }


def write_weather_qc_csv(audit_result: dict[str, Any], out_path: str | Path) -> Path:
    """Scrive la tabella per area con riga `TOTAL` finale in formato CSV."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_FIELDNAMES))
        writer.writeheader()
        for row in audit_result["rows"]:
            writer.writerow(row)
        writer.writerow(audit_result["totals"])
    return path


def _to_repo_relative(path: Path | str) -> str:
    """Restituisce un path POSIX relativo a `PROJECT_ROOT` quando possibile."""
    raw = Path(path)
    root = PROJECT_ROOT.resolve()
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        return candidate.relative_to(root).as_posix()
    except ValueError:
        return raw.as_posix()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit fisico delle covariate meteorologiche E-OBS sul solo split train."
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="File config.yaml del progetto.")
    parser.add_argument("--temp-tolerance", type=float, default=1.0, help="Tolleranza in °C sulle inversioni termiche.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="docs/figures/weather_qc",
        help="Cartella in cui salvare CSV e riepilogo JSON.",
    )
    parser.add_argument(
        "--crop60-only",
        action="store_true",
        help="Ispeziona solo le 31 aree ufficiali crop >= 60% saltando l'audit completo sulle 84 aree.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    train_dir = PROJECT_ROOT / data_cfg["root"] / data_cfg["splits"]["train"]
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train_areas_file = data_cfg.get("train_areas_file")
    if train_areas_file:
        areas_path = Path(train_areas_file)
        if not areas_path.is_absolute():
            areas_path = PROJECT_ROOT / areas_path
        crop60_areas = load_area_list(areas_path)
    else:
        crop60_areas = None

    audit_crop60 = audit_weather_qc(
        train_dir,
        allowed_areas=crop60_areas,
        temp_tolerance=args.temp_tolerance,
    )
    csv_crop60 = write_weather_qc_csv(audit_crop60, out_dir / "weather_qc_train_crop60.csv")

    summary: dict[str, Any] = {
        "temp_tolerance": float(args.temp_tolerance),
        "crop60": {
            "n_areas": audit_crop60["n_areas"],
            "totals": audit_crop60["totals"],
            "tiles_with_temp_inv": audit_crop60["tiles_with_temp_inv"],
            "temp_inversion_examples": audit_crop60["temp_inversion_examples"],
            "csv_path": _to_repo_relative(csv_crop60),
        },
    }

    if not args.crop60_only:
        audit_all = audit_weather_qc(train_dir, temp_tolerance=args.temp_tolerance)
        csv_all = write_weather_qc_csv(audit_all, out_dir / "weather_qc_train_all84.csv")
        summary["all84"] = {
            "n_areas": audit_all["n_areas"],
            "totals": audit_all["totals"],
            "tiles_with_temp_inv": audit_all["tiles_with_temp_inv"],
            "temp_inversion_examples": audit_all["temp_inversion_examples"],
            "csv_path": _to_repo_relative(csv_all),
        }

    summary_path = out_dir / "weather_qc_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    t60 = audit_crop60["totals"]
    print(
        f"[crop60: {audit_crop60['n_areas']} aree, {t60['windows']} finestre, {t60['hist_steps']} hist / {t60['fut_steps']} fut] "
        f"temp_inv>{args.temp_tolerance}C={t60['temp_inv_gt_tol']} (invalidati={t60['hist_invalid_values']}), "
        f"wind==0={t60['wind_zero']}, fut_rain<0={t60['fut_rain_neg']}, fut_clouds<0={t60['fut_clouds_neg']}"
    )
    if "all84" in summary:
        t84 = summary["all84"]["totals"]
        print(
            f"[all84: {summary['all84']['n_areas']} aree, {t84['windows']} finestre, {t84['hist_steps']} hist / {t84['fut_steps']} fut] "
            f"temp_inv>{args.temp_tolerance}C={t84['temp_inv_gt_tol']} (invalidati={t84['hist_invalid_values']}), "
            f"wind==0={t84['wind_zero']}, fut_rain<0={t84['fut_rain_neg']}, fut_clouds<0={t84['fut_clouds_neg']}"
        )
    print(f"Salvato report Weather QC in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
