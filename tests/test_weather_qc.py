"""Test unitari e di integrazione per il quality check fisico meteo (Weather QC)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.contract import (
    DOMAIN_FEATURE_NAMES,
    FEATURE_NAMES,
    N_DEFAULT_FEATURES,
    N_FUTURE,
    N_TARGETS,
    TARGET_NAMES,
)
from src.dataset import PreprocessingConfig, VegetationDataset
from src.preprocessing import (
    ArcsinhScaler,
    apply_future_weather_clip,
    apply_history_weather_qc,
)
from src.weather_qc import audit_weather_qc, write_weather_qc_csv

_IDX_WIND = FEATURE_NAMES.index("wind")
_IDX_HUM = FEATURE_NAMES.index("humidity")
_IDX_IRR = FEATURE_NAMES.index("solar_irradiance")
_IDX_RAIN = FEATURE_NAMES.index("rainfall")
_IDX_PRESS = FEATURE_NAMES.index("pressure")
_IDX_TAVG = FEATURE_NAMES.index("avg_temperature")
_IDX_TMIN = FEATURE_NAMES.index("min_temperature")
_IDX_TMAX = FEATURE_NAMES.index("max_temperature")
_IDX_THICK = FEATURE_NAMES.index("thick_clouds")
_IDX_NDVI = FEATURE_NAMES.index("target_history_avg_NDVI_clear_sky")
_IDX_GNDVI = FEATURE_NAMES.index("target_history_avg_GNDVI_clear_sky")
_IDX_EVI = FEATURE_NAMES.index("target_history_avg_EVI_clear_sky")


def _base_weather_rows(n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    vals = np.zeros((n_rows, N_DEFAULT_FEATURES), dtype=np.float32)
    masks = np.zeros((n_rows, N_DEFAULT_FEATURES), dtype=bool)
    vals[:, _IDX_WIND] = 2.5
    vals[:, _IDX_HUM] = 60.0
    vals[:, _IDX_IRR] = 180.0
    vals[:, _IDX_RAIN] = 1.2
    vals[:, _IDX_PRESS] = 1013.0
    vals[:, _IDX_TMIN] = 10.0
    vals[:, _IDX_TAVG] = 15.0
    vals[:, _IDX_TMAX] = 22.0
    vals[:, _IDX_THICK] = 0.2
    vals[:, _IDX_NDVI] = 0.50
    vals[:, _IDX_GNDVI] = 0.45
    vals[:, _IDX_EVI] = 0.35
    return vals, masks


def _dummy_scaler() -> ArcsinhScaler:
    mean = np.zeros(N_DEFAULT_FEATURES, dtype=np.float64)
    var = np.ones(N_DEFAULT_FEATURES, dtype=np.float64)
    t_mean = np.array([0.45, 0.50, 0.32], dtype=np.float64)
    t_var = np.array([0.03, 0.015, 0.025], dtype=np.float64)
    dom_mean = {name: 0.0 for name in DOMAIN_FEATURE_NAMES}
    dom_var = {name: 1.0 for name in DOMAIN_FEATURE_NAMES}
    return ArcsinhScaler(
        mean, var, t_mean, t_var, eps=1e-5, domain_mean=dom_mean, domain_var=dom_var
    )


class TestHistoryWeatherQC(unittest.TestCase):
    def test_physical_bounds_and_immutability(self) -> None:
        vals, masks = _base_weather_rows(6)
        vals[0, _IDX_WIND] = -0.3
        vals[1, _IDX_IRR] = -5.0
        vals[2, _IDX_RAIN] = -0.1
        vals[3, _IDX_HUM] = -1.0
        vals[4, _IDX_HUM] = 105.0
        vals[5, _IDX_PRESS] = 0.0

        vals_orig = vals.copy()
        masks_orig = masks.copy()

        out_v, out_m = apply_history_weather_qc(vals, masks)
        # Input invariati
        np.testing.assert_array_equal(vals, vals_orig)
        np.testing.assert_array_equal(masks, masks_orig)

        expected_flagged = [
            (0, _IDX_WIND),
            (1, _IDX_IRR),
            (2, _IDX_RAIN),
            (3, _IDX_HUM),
            (4, _IDX_HUM),
            (5, _IDX_PRESS),
        ]
        for r, c in expected_flagged:
            self.assertTrue(bool(out_m[r, c]))
            self.assertTrue(np.isnan(out_v[r, c]))

        # Le altre colonne della riga 0 restano valide
        self.assertFalse(bool(out_m[0, _IDX_HUM]))
        self.assertEqual(float(out_v[0, _IDX_HUM]), 60.0)

    def test_temperature_inversions_policies_and_tolerance(self) -> None:
        vals, masks = _base_weather_rows(3)
        # Riga 0: inversione entro tolleranza (10.5 > 10.0 ma diff = 0.5 <= 1.0) -> valida
        vals[0, _IDX_TMIN] = 10.5
        vals[0, _IDX_TAVG] = 10.0
        vals[0, _IDX_TMAX] = 18.0
        # Riga 1: inversione grave (t_min=12, t_avg=4, t_max=26) -> tutta la terna mascherata
        vals[1, _IDX_TMIN] = 12.0
        vals[1, _IDX_TAVG] = 4.0
        vals[1, _IDX_TMAX] = 26.0
        # Riga 2: già mancante un membro, ma t_avg > t_max + 1.0 -> mascherati i membri validi
        masks[2, _IDX_TMIN] = True
        vals[2, _IDX_TMIN] = np.nan
        vals[2, _IDX_TAVG] = 16.0
        vals[2, _IDX_TMAX] = 13.0

        out_v, out_m = apply_history_weather_qc(vals, masks, temp_tolerance=1.0, temp_policy="mask_triplet")
        for c in (_IDX_TAVG, _IDX_TMIN, _IDX_TMAX):
            self.assertFalse(bool(out_m[0, c]))
            self.assertTrue(bool(out_m[1, c]))
            self.assertTrue(np.isnan(out_v[1, c]))
            self.assertTrue(bool(out_m[2, c]))
            self.assertTrue(np.isnan(out_v[2, c]))

        # Con policy="ignore" le temperature non vengono toccate, ma gli altri check restano attivi
        vals[1, _IDX_RAIN] = -2.0
        out_v_ign, out_m_ign = apply_history_weather_qc(vals, masks, temp_tolerance=1.0, temp_policy="ignore")
        for c in (_IDX_TAVG, _IDX_TMIN, _IDX_TMAX):
            self.assertFalse(bool(out_m_ign[1, c]))
        self.assertTrue(bool(out_m_ign[1, _IDX_RAIN]))
        self.assertTrue(np.isnan(out_v_ign[1, _IDX_RAIN]))

    def test_validation_errors(self) -> None:
        vals, masks = _base_weather_rows(2)
        with self.assertRaises(ValueError):
            apply_history_weather_qc(vals, masks, temp_tolerance=-0.1)
        with self.assertRaises(ValueError):
            apply_history_weather_qc(vals, masks, temp_policy="drop_row")


class TestFutureWeatherClip(unittest.TestCase):
    def test_clips_only_supported_valid_columns_and_preserves_masks(self) -> None:
        vals, masks = _base_weather_rows(3)
        vals[0, _IDX_WIND] = -1.5
        vals[0, _IDX_IRR] = -12.0
        vals[0, _IDX_RAIN] = -0.8
        vals[0, _IDX_HUM] = 112.0
        vals[1, _IDX_HUM] = -5.0
        # Colonne escluse dal clipping: nubi negative, pressione <= 0, inversione termica
        vals[0, _IDX_THICK] = -0.4
        vals[0, _IDX_PRESS] = -10.0
        vals[0, _IDX_TAVG] = 25.0
        vals[0, _IDX_TMAX] = 20.0
        # Riga 2 ha rainfall già mascherato: deve restare NaN
        masks[2, _IDX_RAIN] = True
        vals[2, _IDX_RAIN] = np.nan

        vals_orig = vals.copy()
        out_v, out_m = apply_future_weather_clip(vals, masks)
        np.testing.assert_array_equal(vals, vals_orig)
        np.testing.assert_array_equal(out_m, masks)

        self.assertEqual(float(out_v[0, _IDX_WIND]), 0.0)
        self.assertEqual(float(out_v[0, _IDX_IRR]), 0.0)
        self.assertEqual(float(out_v[0, _IDX_RAIN]), 0.0)
        self.assertEqual(float(out_v[0, _IDX_HUM]), 100.0)
        self.assertEqual(float(out_v[1, _IDX_HUM]), 0.0)

        # Nubi, pressione e temperature non vanno clippati
        self.assertAlmostEqual(float(out_v[0, _IDX_THICK]), -0.4, places=6)
        self.assertAlmostEqual(float(out_v[0, _IDX_PRESS]), -10.0, places=6)
        self.assertAlmostEqual(float(out_v[0, _IDX_TAVG]), 25.0, places=6)
        self.assertTrue(np.isnan(out_v[2, _IDX_RAIN]))


class TestDatasetAndAuditIntegration(unittest.TestCase):
    def _write_synthetic_split(self, root: Path) -> Path:
        split_dir = root / "train_syn"
        split_dir.mkdir(parents=True, exist_ok=True)
        area = "34TDP"

        h, hm = _base_weather_rows(6)
        hm[:, 18:21] = True
        hm[[0, 2, 5], 18:21] = False
        h[:, 18:21] = np.where(hm[:, 18:21], np.nan, h[:, 18:21])
        # Inversione termica storica sulla riga 3
        h[3, _IDX_TMIN] = 12.0
        h[3, _IDX_TAVG] = 4.0
        h[3, _IDX_TMAX] = 26.0

        f, fm = _base_weather_rows(5)
        fm[:, 18:21] = True
        f[:, 18:21] = np.nan
        # Rumore futuro non fisico
        f[1, _IDX_RAIN] = -3.0
        f[2, _IDX_HUM] = 108.0
        f[2, _IDX_THICK] = -0.5

        h_arr = np.empty(1, dtype=object)
        hm_arr = np.empty(1, dtype=object)
        f_arr = np.empty(1, dtype=object)
        fm_arr = np.empty(1, dtype=object)
        fn_arr = np.empty(1, dtype=object)
        hts_arr = np.empty(1, dtype=object)
        h_arr[0] = h
        hm_arr[0] = hm
        f_arr[0] = f
        fm_arr[0] = fm
        fn_arr[0] = np.zeros_like(f)
        hts_arr[0] = np.array([f"2018-04-2{i+1}T00:00:00" for i in range(6)])

        np.savez(
            split_dir / f"{area}.npz",
            history=h_arr,
            history_mask=hm_arr,
            future=f_arr,
            future_mask=fm_arr,
            future_noise=fn_arr,
            history_timestamps=hts_arr,
            target=np.full((1, N_FUTURE, N_TARGETS), 0.5, dtype=np.float32),
            target_mask=np.zeros((1, N_FUTURE, N_TARGETS), dtype=bool),
            future_target_positions=np.array([[1, 2, 4]], dtype=np.int64),
            climate=np.array(["Csa"]),
        )
        with open(split_dir / f"{area}.json", "w", encoding="utf-8") as fp:
            json.dump(
                {
                    "feature_names": list(FEATURE_NAMES),
                    "target_names": list(TARGET_NAMES),
                    "metadata_records": [{"climate": "Csa"}],
                },
                fp,
            )
        return split_dir

    def test_preprocessing_config_backward_compatibility(self) -> None:
        cfg_default = PreprocessingConfig.from_config({})
        self.assertFalse(cfg_default.clean_history_weather)
        self.assertEqual(cfg_default.weather_temp_tolerance, 1.0)
        self.assertEqual(cfg_default.weather_temp_policy, "mask_triplet")
        self.assertFalse(cfg_default.clip_future_weather)

    def test_dataset_qc_propagates_to_domain_features_and_future_clip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            split_dir = self._write_synthetic_split(Path(tmp))
            scaler = _dummy_scaler()
            prep = PreprocessingConfig(
                normalize_features=False,
                normalize_targets=False,
                drop_features=("wind",),
                clean_history_weather=True,
                clip_future_weather=True,
                domain_features=tuple(DOMAIN_FEATURE_NAMES),
            )
            ds = VegetationDataset(split_dir, scaler=scaler, preprocessing=prep)
            item = ds[0]

            f_names = ds.feature_names
            # Inversione termica alla riga 3 -> t_min/t_avg/t_max e derivate termiche mascherate
            for name in (
                "avg_temperature",
                "min_temperature",
                "max_temperature",
                "vpd",
                "gdd",
                "heat_stress",
                "diurnal_temp_range",
            ):
                col = f_names.index(name)
                self.assertTrue(bool(item["history_mask"][3, col]), msg=f"{name} non mascherato alla riga 3")
                self.assertEqual(float(item["history"][3, col]), 0.0)
                self.assertFalse(bool(item["history_mask"][0, col]))

            # Future clip: rainfall >= 0, humidity <= 100, maschera ancora False, nubi intatte
            col_rain = f_names.index("rainfall")
            col_hum = f_names.index("humidity")
            col_thick = f_names.index("thick_clouds")
            self.assertFalse(bool(item["future_mask"][1, col_rain]))
            self.assertEqual(float(item["future"][1, col_rain]), 0.0)
            self.assertFalse(bool(item["future_mask"][2, col_hum]))
            self.assertEqual(float(item["future"][2, col_hum]), 100.0)
            self.assertAlmostEqual(float(item["future"][2, col_thick]), -0.5, places=6)

            # Verifica audit_weather_qc e write_weather_qc_csv sugli stessi dati sintetici
            audit = audit_weather_qc(split_dir, temp_tolerance=1.0)
            totals = audit["totals"]
            self.assertEqual(totals["windows"], 1)
            self.assertEqual(totals["temp_inv_gt_tol"], 1)
            self.assertEqual(totals["hist_invalid_values"], 3)
            self.assertEqual(totals["fut_rain_neg"], 1)
            self.assertEqual(totals["fut_hum_gt100"], 1)
            self.assertEqual(totals["fut_clouds_neg"], 1)
            self.assertEqual(len(audit["temp_inversion_examples"]), 1)
            self.assertEqual(audit["temp_inversion_examples"][0]["date"], "2018-04-24")

            csv_out = write_weather_qc_csv(audit, Path(tmp) / "qc.csv")
            self.assertTrue(csv_out.is_file())


if __name__ == "__main__":
    unittest.main()
