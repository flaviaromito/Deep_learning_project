"""Test unitari per l'analisi degli errori (src/error_analysis.py).

Usano predizioni sintetiche e cartelle temporanee: non serve DATA/ e non si scrive in runs/.
Esecuzione:  python -m unittest discover tests
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.contract import N_FUTURE, QUANTILES, TARGET_SHORT_NAMES
from src.error_analysis import analyze_split, main

N_TARGETS = len(TARGET_SHORT_NAMES)
NDVI = TARGET_SHORT_NAMES.index("NDVI")


def _synthetic(n_windows: int = 4) -> dict[str, np.ndarray]:
    """Predizioni con mediana = target + 0.1 e intervallo [target + 0.05, target + 0.15]."""
    rng = np.random.default_rng(0)
    target = rng.uniform(0.3, 0.7, size=(n_windows, N_FUTURE, N_TARGETS)).astype(np.float32)
    offsets = np.array([0.05, 0.10, 0.15], dtype=np.float32)
    preds = target[..., None] + offsets
    days = np.array([[5, 10, 15], [6, 12, 30], [3, 20, 25], [7, 14, 40]], dtype=np.int64)[:n_windows]
    return {
        "preds_raw": preds,
        "target_raw": target,
        "target_mask": np.zeros(target.shape, dtype=bool),
        "last_obs_raw": np.full((n_windows, N_TARGETS), 0.5, dtype=np.float32),
        "target_days": days,
        "target_delta_t": np.zeros(days.shape, dtype=np.float32),
        "forecast_date": np.array(["2021-01-15", "2021-07-01", "2022-07-01", "2022-10-10"][:n_windows]),
    }


def _row(rows: list[dict], grouping: str, group: str, index: str = "NDVI") -> dict:
    matches = [r for r in rows if r["raggruppamento"] == grouping and r["gruppo"] == group and r["indice"] == index]
    if len(matches) != 1:
        raise AssertionError(f"{grouping}/{group}/{index}: trovate {len(matches)} righe")
    return matches[0]


class TestAnalyzeSplit(unittest.TestCase):
    def test_totale_bias_mae_and_coverage(self):
        rows = analyze_split(_synthetic(), "id")
        for name in TARGET_SHORT_NAMES:
            total = _row(rows, "totale", "Tutti", name)
            self.assertEqual(total["n_target"], 4 * N_FUTURE)
            self.assertEqual(total["n_finestre"], 4)
            self.assertAlmostEqual(total["bias"], 0.1, places=5)
            self.assertAlmostEqual(total["mae"], 0.1, places=5)
            self.assertAlmostEqual(total["sotto_q10"], 1.0)
            self.assertAlmostEqual(total["sopra_q90"], 0.0)
            self.assertAlmostEqual(total["copertura_80"], 0.0)
            self.assertAlmostEqual(total["ampiezza_media"], 0.1, places=5)

    def test_mase_uses_same_targets_as_persistence(self):
        data = _synthetic()
        rows = analyze_split(data, "id")
        total = _row(rows, "totale", "Tutti")
        naive = np.abs(data["target_raw"][..., NDVI] - 0.5).mean()
        self.assertAlmostEqual(total["mae_persistenza"], naive, places=5)
        self.assertAlmostEqual(total["mase"], 0.1 / naive, places=4)
        self.assertEqual(total["n_persistenza"], 4 * N_FUTURE)

    def test_masked_and_out_of_range_targets_are_excluded(self):
        data = _synthetic()
        data["target_mask"][0, 0, NDVI] = True
        data["target_raw"][1, 1, NDVI] = 5.0
        data["target_raw"][2, 2, NDVI] = np.nan
        rows = analyze_split(data, "id")
        self.assertEqual(_row(rows, "totale", "Tutti")["n_target"], 4 * N_FUTURE - 3)
        self.assertEqual(_row(rows, "totale", "Tutti", "EVI")["n_target"], 4 * N_FUTURE)

    def test_day_bins_and_step_by_day_groups(self):
        rows = analyze_split(_synthetic(), "id")
        expected = {"1–7": 4, "8–14": 3, "15–21": 2, "22–28": 1, "29+": 2}
        for label, count in expected.items():
            self.assertEqual(_row(rows, "giorni", label)["n_target"], count, label)
        self.assertEqual(_row(rows, "passo_giorni", "3 / 29+")["n_target"], 2)
        self.assertEqual(_row(rows, "passo_giorni", "3 / 29+")["giorni_mediani"], 35)
        self.assertEqual(_row(rows, "passo", "3")["n_target"], 4)
        self.assertFalse(any(r["gruppo"] == "Sconosciuto" for r in rows if r["raggruppamento"] == "giorni"))

    def test_target_days_take_precedence_over_zeroed_delta_t(self):
        data = _synthetic()
        rows = analyze_split(data, "id")
        self.assertEqual(_row(rows, "giorni", "29+")["n_target"], 2)
        del data["target_days"]
        with self.assertRaisesRegex(ValueError, "giorni dal t0 assenti"):
            analyze_split(data, "id")

    def test_delta_t_fallback_when_target_days_missing(self):
        data = _synthetic()
        data["target_delta_t"] = data.pop("target_days").astype(np.float32)
        rows = analyze_split(data, "id")
        self.assertEqual(_row(rows, "giorni", "29+")["n_target"], 2)

    def test_ndvi_regime_and_drop_groups(self):
        data = _synthetic()
        data["last_obs_raw"][:, NDVI] = [0.2, 0.4, 0.6, 0.8]
        data["target_raw"][:, :, NDVI] = [[0.3], [0.45], [0.6], [0.5]]
        data["preds_raw"][:, :, NDVI] = data["target_raw"][:, :, NDVI, None] + [0.05, 0.10, 0.15]
        rows = analyze_split(data, "id")
        for label in ("<0.30", "0.30–<0.55", "0.55–<0.72", "≥0.72"):
            self.assertEqual(_row(rows, "regime_ndvi_t0", label)["n_finestre"], 1, label)
        drop = _row(rows, "variazione_ndvi", "Calo NDVI < −0.20")
        self.assertEqual(drop["n_target"], N_FUTURE)
        self.assertEqual(drop["n_finestre"], 1)
        self.assertAlmostEqual(drop["bias"], 0.1, places=5)
        self.assertEqual(_row(rows, "variazione_ndvi", "ΔNDVI ≥ −0.20")["n_target"], 3 * N_FUTURE)

    def test_seasons_use_forecast_date(self):
        rows = analyze_split(_synthetic(), "id")
        self.assertEqual(_row(rows, "stagione", "Inverno")["n_finestre"], 1)
        self.assertEqual(_row(rows, "stagione", "Estate")["n_finestre"], 2)
        self.assertEqual(_row(rows, "stagione_anno", "Estate 2021")["n_finestre"], 1)
        self.assertEqual(_row(rows, "stagione_anno", "Estate 2022")["n_finestre"], 1)
        self.assertEqual(_row(rows, "stagione_anno", "Autunno 2022")["n_finestre"], 1)


class TestErrorAnalysisCli(unittest.TestCase):
    def test_main_writes_csv_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for prefix in ("predictions_cqr", "predictions"):
                np.savez_compressed(tmp / f"{prefix}_id.npz", **_synthetic())
            for raw in (False, True):
                out = tmp / ("raw" if raw else "cqr")
                argv = [str(tmp), "--splits", "id", "--output-dir", str(out)] + (["--raw"] if raw else [])
                self.assertEqual(main(argv), 0)
                for name in ("metriche_per_gruppo.csv", "errore_per_orizzonte.png", "errori_ndvi.png"):
                    self.assertTrue((out / name).is_file(), name)
                with (out / "metriche_per_gruppo.csv").open(encoding="utf-8-sig") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual({r["split"] for r in rows}, {"id"})
                self.assertIn("copertura_80", rows[0])

    def test_main_reports_missing_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                main([tmp, "--splits", "id"])


if __name__ == "__main__":
    unittest.main()
