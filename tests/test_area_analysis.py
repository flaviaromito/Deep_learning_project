"""Test unitari per l'analisi per singola area (src/area_analysis.py).

Usano predizioni sintetiche e cartelle temporanee: non serve DATA/ e non si scrive in runs/.
Esecuzione:  python -m unittest discover tests
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.area_analysis import analyze_areas, main, summarize_latitude_bands
from src.contract import N_FUTURE, QUANTILES, TARGET_SHORT_NAMES
from src.metrics import metrics

N_TARGETS = len(TARGET_SHORT_NAMES)
NDVI = TARGET_SHORT_NAMES.index("NDVI")


def _synthetic_areas(
    area_labels: list[str],
    windows_per_area: list[int],
    *,
    use_target_days: bool = True,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    areas = np.concatenate([np.repeat(lbl, n) for lbl, n in zip(area_labels, windows_per_area)])
    n_win = len(areas)
    target = rng.uniform(0.25, 0.75, size=(n_win, N_FUTURE, N_TARGETS)).astype(np.float32)
    last_obs = np.clip(target[:, 0, :] + rng.normal(0.0, 0.08, size=(n_win, N_TARGETS)), -0.5, 0.9).astype(np.float32)
    median = target + rng.normal(0.0, 0.03, size=(n_win, N_FUTURE, N_TARGETS)).astype(np.float32)
    preds = np.stack([median - 0.04, median, median + 0.04], axis=-1).astype(np.float32)
    days = rng.choice([5, 12, 20, 32], size=(n_win, N_FUTURE)).astype(np.int64)
    dates = np.array(["2021-01-15" if i % 4 == 0 else "2021-07-10" for i in range(n_win)])
    out: dict[str, np.ndarray] = {
        "preds_raw": preds,
        "target_raw": target,
        "target_mask": np.zeros(target.shape, dtype=bool),
        "last_obs_raw": last_obs,
        "areas": areas,
        "forecast_date": dates,
    }
    if use_target_days:
        out["target_days"] = days
        out["target_delta_t"] = np.zeros(days.shape, dtype=np.float32)
    else:
        out["target_delta_t"] = days.astype(np.float32)
    return out


class TestAreaAnalysis(unittest.TestCase):
    def test_analyze_areas_matches_official_metrics_and_handles_masks_and_dates(self):
        data = _synthetic_areas(["50.75", "36.25"], [6, 4], use_target_days=True, seed=3)
        data["target_mask"][0, 0, NDVI] = True
        data["target_raw"][1, 1, 1] = np.nan
        data["target_raw"][2, 2, 2] = 1.5  # escluso da |y| <= 1.0

        rows = analyze_areas(data)
        self.assertEqual([r["area"] for r in rows], ["36.25", "50.75"])

        # Verifica corrispondenza esatta su area "50.75" con src.metrics.metrics
        sel = data["areas"] == "50.75"
        y_m = np.where(data["target_mask"][sel], np.nan, data["target_raw"][sel].astype(np.float64))
        official = [
            metrics(
                data["preds_raw"][sel, :, c, :].astype(np.float64),
                y_m[:, :, c],
                data["last_obs_raw"][sel, c].astype(np.float64),
                QUANTILES,
            )
            for c in range(N_TARGETS)
        ]
        r50 = rows[1]
        self.assertEqual(r50["n_finestre"], 6)
        self.assertEqual(r50["n_target_ndvi"], official[NDVI]["n_items"])
        self.assertAlmostEqual(r50["mae"], float(np.mean([m["mae"] for m in official])), places=10)
        self.assertAlmostEqual(r50["mase"], float(np.mean([m["mase"] for m in official])), places=10)
        self.assertAlmostEqual(r50["crps"], float(np.mean([m["crps"] for m in official])), places=10)
        self.assertAlmostEqual(r50["copertura_80"], float(np.mean([m["coverage"] for m in official])), places=10)
        self.assertAlmostEqual(r50["quota_inverno"], 2 / 6, places=10)  # indici 0 e 4 su [0..5]
        self.assertTrue(np.isfinite(r50["giorni_mediani"]))
        self.assertGreater(r50["giorni_mediani"], 0.0)

    def test_numeric_vs_lexicographic_sorting_and_delta_t_fallback(self):
        data_num = _synthetic_areas(["60.25", "36.25", "50.75", "9.50"], [2, 2, 2, 2], use_target_days=False, seed=4)
        rows_num = analyze_areas(data_num)
        self.assertEqual([r["area"] for r in rows_num], ["9.50", "36.25", "50.75", "60.25"])

        data_str = _synthetic_areas(["31TCG", "30TWK", "29SND"], [2, 2, 2], seed=5)
        rows_str = analyze_areas(data_str)
        self.assertEqual([r["area"] for r in rows_str], ["29SND", "30TWK", "31TCG"])
        with self.assertRaises(ValueError):
            summarize_latitude_bands(data_str)

    def test_summarize_latitude_bands_is_target_weighted(self):
        # Due aree nella stessa fascia (Sud): una grande con errore alto, una piccola con errore zero.
        data = _synthetic_areas(["36.25", "37.25"], [1, 9], seed=8)
        sel_small = data["areas"] == "36.25"
        sel_large = data["areas"] == "37.25"
        # Area piccola: errore 0.0
        data["preds_raw"][sel_small] = data["target_raw"][sel_small, ..., None]
        # Area grande: errore mediana 0.20
        t_large = data["target_raw"][sel_large]
        data["preds_raw"][sel_large] = np.stack([t_large + 0.15, t_large + 0.20, t_large + 0.25], axis=-1)

        band_rows = summarize_latitude_bands(data)
        self.assertEqual(len(band_rows), 1)
        sud = band_rows[0]
        self.assertEqual(sud["n_aree"], 2)
        self.assertEqual(sud["n_finestre"], 10)
        # Media pesata per finestre: 0.1 * 0.0 + 0.9 * 0.20 = 0.18 (non 0.10!)
        self.assertAlmostEqual(sud["mae"], 0.18, places=5)


class TestAreaAnalysisCli(unittest.TestCase):
    def test_main_numeric_and_non_numeric_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Aree numeriche -> scrive CSV area, CSV fasce e PNG profilo
            data_num = _synthetic_areas(["36.75", "50.75", "59.75"], [4, 6, 3], seed=9)
            np.savez_compressed(tmp_path / "predictions_cqr_ood_s.npz", **data_num)
            out_num = tmp_path / "out_num"
            self.assertEqual(main([str(tmp_path), "--split", "ood_s", "--output-dir", str(out_num)]), 0)
            self.assertTrue((out_num / "metriche_per_area.csv").is_file())
            self.assertTrue((out_num / "metriche_per_fascia_latitudine.csv").is_file())
            self.assertTrue((out_num / "errore_per_latitudine_ood_s.png").is_file())
            with (out_num / "metriche_per_area.csv").open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["area"] for r in rows], ["36.75", "50.75", "59.75"])

            # 2. Aree non numeriche (--raw) -> scrive solo metriche_per_area.csv
            data_str = _synthetic_areas(["30TWK", "31TCG"], [3, 4], seed=10)
            np.savez_compressed(tmp_path / "predictions_id.npz", **data_str)
            out_str = tmp_path / "out_str"
            self.assertEqual(main([str(tmp_path), "--split", "id", "--raw", "--output-dir", str(out_str)]), 0)
            self.assertTrue((out_str / "metriche_per_area.csv").is_file())
            self.assertFalse((out_str / "metriche_per_fascia_latitudine.csv").exists())
            self.assertFalse((out_str / "errore_per_latitudine_id.png").exists())

            # 3. File mancante -> SystemExit
            with self.assertRaises(SystemExit):
                main([str(tmp_path), "--split", "ood_t"])


if __name__ == "__main__":
    unittest.main()
