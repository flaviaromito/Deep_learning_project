"""Test unitari per scaler standardization_arcsinh e split train/val (src/preprocessing.py)."""

from __future__ import annotations

import copy
import unittest

import numpy as np
import torch

from src.config import PROJECT_ROOT, load_config
from src.contract import (
    DOMAIN_CHLOROPHYLL_FEATURES,
    DOMAIN_FEATURE_NAMES,
    FEATURE_NAMES,
    N_DEFAULT_FEATURES,
    N_FUTURE,
    N_QUANTILES,
    N_TARGETS,
)
from src.preprocessing import (
    TRAIN_WIND_POSITIVE_MEAN,
    TRAIN_WIND_POSITIVE_VAR,
    ArcsinhScaler,
    AreaInfo,
    apply_wind_zero_mask,
    compute_domain_feature_stats,
    compute_domain_features,
    compute_positive_wind_stats,
    load_area_list,
    make_kfold_splits,
    make_train_val_split,
    resolve_train_areas,
    split_areas_balanced,
    split_areas_kfold,
    split_samples_random,
)


def _make_dummy_scaler() -> ArcsinhScaler:
    mean = np.linspace(-2.0, 10.0, N_DEFAULT_FEATURES)
    var = np.linspace(0.5, 25.0, N_DEFAULT_FEATURES)
    target_mean = np.array([0.45, 0.50, 0.32])
    target_var = np.array([0.03, 0.015, 0.025])
    dom_mean = {name: 0.0 for name in DOMAIN_FEATURE_NAMES}
    dom_var = {name: 1.0 for name in DOMAIN_FEATURE_NAMES}
    return ArcsinhScaler(
        mean, var, target_mean, target_var, eps=1e-5, domain_mean=dom_mean, domain_var=dom_var
    )


class TestArcsinhScaler(unittest.TestCase):
    def test_roundtrip_features_numpy_and_torch(self) -> None:
        scaler = _make_dummy_scaler()
        rng = np.random.default_rng(0)
        x_np = rng.normal(loc=5.0, scale=10.0, size=(4, 15, N_DEFAULT_FEATURES)).astype(np.float32)

        y_np = scaler.transform_features(x_np)
        x_rec_np = scaler.inverse_transform_features(y_np)
        self.assertEqual(y_np.dtype, np.float32)
        np.testing.assert_allclose(x_rec_np, x_np, rtol=1e-5, atol=1e-5)

        x_t = torch.from_numpy(x_np)
        y_t = scaler.transform_features(x_t)
        x_rec_t = scaler.inverse_transform_features(y_t)
        self.assertEqual(y_t.dtype, torch.float32)
        self.assertTrue(torch.allclose(y_t, torch.from_numpy(y_np), rtol=1e-5, atol=1e-5))
        self.assertTrue(torch.allclose(x_rec_t, x_t, rtol=1e-5, atol=1e-5))

    def test_nan_preserved_without_interpolation(self) -> None:
        scaler = _make_dummy_scaler()
        x = np.ones((2, 5, N_DEFAULT_FEATURES), dtype=np.float32)
        x[0, 2, 0] = np.nan
        x[1, 4, 18:] = np.nan

        y = scaler.transform_features(x)
        self.assertTrue(np.array_equal(np.isnan(y), np.isnan(x)))

        y_t = scaler.transform_features(torch.from_numpy(x))
        self.assertTrue(torch.equal(torch.isnan(y_t), torch.from_numpy(np.isnan(x))))

    def test_feature_subset_for_drop_features(self) -> None:
        scaler = _make_dummy_scaler()
        rng = np.random.default_rng(1)
        x_full = rng.normal(size=(3, 7, N_DEFAULT_FEATURES)).astype(np.float32)
        keep_idx = list(range(1, N_DEFAULT_FEATURES))  # es. drop "wind" (indice 0)

        y_full = scaler.transform_features(x_full)
        y_sub = scaler.transform_features(x_full[..., keep_idx], feature_indices=keep_idx)
        np.testing.assert_allclose(y_sub, y_full[..., keep_idx], rtol=1e-6, atol=1e-6)

        x_sub_rec = scaler.inverse_transform_features(y_sub, feature_indices=keep_idx)
        np.testing.assert_allclose(x_sub_rec, x_full[..., keep_idx], rtol=1e-5, atol=1e-5)

    def test_targets_and_predictions_inverse_axis_and_monotonicity(self) -> None:
        scaler = _make_dummy_scaler()
        # (B=4, H=3, C=3)
        y_raw = torch.tensor(
            [[[0.2, 0.3, 0.1], [0.4, 0.5, 0.2], [0.6, 0.7, 0.3]]] * 4,
            dtype=torch.float32,
        )
        y_scaled = scaler.transform_targets(y_raw)
        y_rec = scaler.inverse_transform_targets(y_scaled)
        self.assertTrue(torch.allclose(y_rec, y_raw, rtol=1e-5, atol=1e-5))

        # Predizioni (B, H=3, C=3, Q=3) con quantili ordinati q10 < q50 < q90
        preds_scaled = torch.stack([y_scaled - 0.25, y_scaled, y_scaled + 0.25], dim=-1)
        self.assertEqual(tuple(preds_scaled.shape), (4, N_FUTURE, N_TARGETS, N_QUANTILES))

        preds_raw = scaler.inverse_transform_predictions(preds_scaled)
        # La mediana (q=1) deve coincidere esattamente con y_raw
        self.assertTrue(torch.allclose(preds_raw[..., 1], y_raw, rtol=1e-5, atol=1e-5))
        # sinh è strettamente crescente -> monotonicità preservata
        self.assertTrue((preds_raw[..., 0] < preds_raw[..., 1]).all().item())
        self.assertTrue((preds_raw[..., 1] < preds_raw[..., 2]).all().item())

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            ArcsinhScaler(
                np.zeros(N_DEFAULT_FEATURES),
                np.ones(N_DEFAULT_FEATURES),
                np.zeros(N_TARGETS),
                np.ones(N_TARGETS),
                mode="minmax",
            )
        with self.assertRaises(ValueError):
            ArcsinhScaler(
                np.zeros(N_DEFAULT_FEATURES),
                -np.ones(N_DEFAULT_FEATURES),
                np.zeros(N_TARGETS),
                np.ones(N_TARGETS),
            )
        scaler = _make_dummy_scaler()
        with self.assertRaises(ValueError):
            scaler.transform_features(np.zeros((2, 5, 10), dtype=np.float32))
        with self.assertRaises(ValueError):
            scaler.inverse_transform_predictions(torch.zeros((2, 3, 4, 3)))

    def test_from_config_real_train_scaler(self) -> None:
        cfg = load_config()
        scaler_path = PROJECT_ROOT / cfg["data"]["root"] / cfg["data"]["scaler_file"]
        if not scaler_path.is_file():
            self.skipTest("DATA/ non presente nel workspace.")
        scaler = ArcsinhScaler.from_config(cfg)
        self.assertEqual(scaler.mode, "standardization_arcsinh")
        self.assertAlmostEqual(scaler.eps, 1e-5)
        self.assertEqual(scaler.mean.shape, (N_DEFAULT_FEATURES,))
        self.assertEqual(scaler.target_mean.shape, (N_TARGETS,))
        if cfg.get("preprocessing", {}).get("mask_wind_zeros", False):
            self.assertAlmostEqual(float(scaler.mean[0]), TRAIN_WIND_POSITIVE_MEAN, places=9)
            self.assertAlmostEqual(float(scaler.var[0]), TRAIN_WIND_POSITIVE_VAR, places=9)

        # Se mask_wind_zeros è False, restano le statistiche grezze di scaler.json.
        cfg_raw = copy.deepcopy(cfg)
        cfg_raw["preprocessing"]["mask_wind_zeros"] = False
        scaler_raw = ArcsinhScaler.from_config(cfg_raw)
        self.assertNotAlmostEqual(float(scaler_raw.mean[0]), TRAIN_WIND_POSITIVE_MEAN, places=2)

        train_dir = PROJECT_ROOT / cfg["data"]["root"] / cfg["data"]["splits"]["train"]
        if train_dir.is_dir():
            w_mean, w_var = compute_positive_wind_stats(train_dir)
            self.assertAlmostEqual(w_mean, TRAIN_WIND_POSITIVE_MEAN, places=6)
            self.assertAlmostEqual(w_var, TRAIN_WIND_POSITIVE_VAR, places=6)

    def test_domain_features_roundtrip_and_real_train_stats_zero_leakage(self) -> None:
        scaler = _make_dummy_scaler()
        rng = np.random.default_rng(12)
        x_dom = rng.uniform(0.1, 3.0, size=(3, 8, len(DOMAIN_FEATURE_NAMES))).astype(np.float32)
        x_dom[0, 1, 0] = np.nan

        y_dom = scaler.transform_domain_features(x_dom, DOMAIN_FEATURE_NAMES)
        x_rec = scaler.inverse_transform_domain_features(y_dom, DOMAIN_FEATURE_NAMES)
        self.assertTrue(np.array_equal(np.isnan(y_dom), np.isnan(x_dom)))
        valid = ~np.isnan(x_dom)
        np.testing.assert_allclose(x_rec[valid], x_dom[valid], rtol=1e-5, atol=1e-5)

        # Senza domain_mean/domain_var espliciti lo scaler non espone statistiche hardcoded.
        bare_scaler = ArcsinhScaler(
            scaler.mean, scaler.var, scaler.target_mean, scaler.target_var, eps=1e-5
        )
        self.assertIsNone(bare_scaler.domain_stats_dict())
        with self.assertRaises(ValueError):
            bare_scaler.transform_domain_features(x_dom, DOMAIN_FEATURE_NAMES)

        cfg = load_config()
        train_dir = PROJECT_ROOT / cfg["data"]["root"] / cfg["data"]["splits"]["train"]
        if train_dir.is_dir():
            split = make_train_val_split(cfg)
            prep = cfg.get("preprocessing") or {}
            scaler_cfg = ArcsinhScaler.from_config(cfg, train_val_split=split)
            mean_train, var_train = compute_domain_feature_stats(
                train_dir,
                DOMAIN_FEATURE_NAMES,
                allowed_areas=split.train_areas,
                mask_wind_zeros=bool(prep.get("mask_wind_zeros", False)),
                clean_history_weather=bool(prep.get("clean_history_weather", False)),
                weather_temp_tolerance=float(prep.get("weather_temp_tolerance", 1.0)),
                weather_temp_policy=str(prep.get("weather_temp_policy", "mask_triplet")),
            )
            mean_all84, _ = compute_domain_feature_stats(train_dir, DOMAIN_FEATURE_NAMES)
            for name in DOMAIN_FEATURE_NAMES:
                self.assertAlmostEqual(scaler_cfg.domain_mean[name], mean_train[name], places=8)
                self.assertAlmostEqual(scaler_cfg.domain_var[name], var_train[name], places=8)
            # Verifica zero leakage: le statistiche train-only (20 aree) differiscono da quelle su tutte le 84 aree.
            self.assertNotAlmostEqual(scaler_cfg.domain_mean["vpd"], mean_all84["vpd"], places=3)

            # Verifica supporto `indices` in compute_domain_feature_stats.
            m_idx, _ = compute_domain_feature_stats(train_dir, ("vpd",), indices=[0, 1, 2])
            self.assertIn("vpd", m_idx)
            self.assertTrue(np.isfinite(m_idx["vpd"]))

    def test_wind_zero_mask_and_domain_formulas_without_cross_window_leakage(self) -> None:
        # Costruiamo 2 finestre concatenate (lunghezza 4 + lunghezza 4 = 8 righe)
        raw = np.ones((8, N_DEFAULT_FEATURES), dtype=np.float32)
        mask = np.zeros((8, N_DEFAULT_FEATURES), dtype=bool)

        # Wind == 0.0 su riga 1, wind > 0 su riga 0, wind già NaN su riga 2
        raw[0, 0] = 3.5
        raw[1, 0] = 0.0
        raw[2, 0] = np.nan
        mask[2, 0] = True
        val_w, msk_w = apply_wind_zero_mask(raw, mask)
        self.assertFalse(msk_w[0, 0])
        self.assertTrue(msk_w[1, 0])
        self.assertTrue(np.isnan(val_w[1, 0]))
        self.assertTrue(msk_w[2, 0])

        # Impostiamo valori noti di T_avg=25°C, T_min=15°C, T_max=34°C, RH=50%, nubi=2+3+5=10
        raw[:, 1] = 50.0   # humidity
        raw[:, 5] = 25.0   # avg_temperature
        raw[:, 6] = 15.0   # min_temperature
        raw[:, 7] = 34.0   # max_temperature
        raw[:, 8] = 2.0    # thick_clouds
        raw[:, 9] = 3.0    # thin_clouds
        raw[:, 10] = 5.0   # clouds_shadows

        # Clear-sky solo su righe (0, 3) nella finestra 1 e (4, 7) nella finestra 2
        mask[:, 18:21] = True
        raw[:, 18:21] = np.nan
        for r, (nd, gn, ev) in [(0, (0.40, 0.50, 0.30)), (3, (0.70, 0.65, 0.54)),
                                (4, (0.20, 0.30, 0.15)), (7, (0.50, 0.48, 0.36))]:
            mask[r, 18:21] = False
            raw[r, 18:21] = [nd, gn, ev]

        dom_h, dmsk_h = compute_domain_features(raw, mask, DOMAIN_FEATURE_NAMES, is_future=False)
        idx = {name: i for i, name in enumerate(DOMAIN_FEATURE_NAMES)}

        # Verifica formule fisiche esatte alla riga 0
        expected_vpd = 0.6108 * np.exp((17.27 * 25.0) / (25.0 + 237.3)) * 0.5
        self.assertAlmostEqual(float(dom_h[0, idx["vpd"]]), expected_vpd, places=5)
        self.assertAlmostEqual(float(dom_h[0, idx["gdd"]]), 20.0, places=5)
        self.assertAlmostEqual(float(dom_h[0, idx["heat_stress"]]), 4.0, places=5)
        self.assertAlmostEqual(float(dom_h[0, idx["diurnal_temp_range"]]), 19.0, places=5)
        self.assertAlmostEqual(float(dom_h[0, idx["cloud_cover_total"]]), 10.0, places=5)
        # CI_green(0.50) = 2*0.50 / (1 - 0.50) = 2.0; Green/Red = ((1-0.5)/(1+0.5))*((1+0.4)/(1-0.4)) = 7/9
        self.assertAlmostEqual(float(dom_h[0, idx["ci_green_clear_sky"]]), 2.0, places=5)
        self.assertAlmostEqual(float(dom_h[0, idx["green_red_ratio_clear_sky"]]), 7.0 / 9.0, places=5)

        # Nessuna interpolazione sulle righe nuvolose (1, 2, 5, 6)
        for r in (1, 2, 5, 6):
            for ch in DOMAIN_CHLOROPHYLL_FEATURES:
                self.assertTrue(dmsk_h[r, idx[ch]])

        # Le slope clear-sky non sono più duplicate in domain_features (vivono in extract_clear_sky_trends)
        with self.assertRaises(ValueError):
            compute_domain_features(raw, mask, ("ndvi_slope_clear_sky",), is_future=False)

        # In future tutte le feature della clorofilla devono essere 100% mascherate
        _, dmsk_f = compute_domain_features(raw, mask, DOMAIN_FEATURE_NAMES, is_future=True)
        for ch in DOMAIN_CHLOROPHYLL_FEATURES:
            self.assertTrue(dmsk_f[:, idx[ch]].all())


class TestTrainValSplit(unittest.TestCase):
    def _synthetic_areas(self) -> list[AreaInfo]:
        return [
            AreaInfo("A01", 1000, {"Csa": 1000}),
            AreaInfo("A02", 600, {"Csa": 600}),
            AreaInfo("A03", 300, {"Csa": 300}),
            AreaInfo("A04", 100, {"Csa": 100}),
            AreaInfo("B01", 800, {"BSk": 800}),
            AreaInfo("B02", 400, {"BSk": 400}),
            AreaInfo("B03", 200, {"BSk": 200}),
            AreaInfo("C01", 500, {"Dfb": 500}),
            AreaInfo("C02", 300, {"Dfb": 300}),
            AreaInfo("C03", 150, {"Dfb": 150}),
            AreaInfo("C04", 50, {"Dfb": 50}),
            # Clima presente in una sola area: deve restare sempre nel train
            AreaInfo("D01", 120, {"Dfa": 120}),
        ]

    def test_balanced_area_split_synthetic(self) -> None:
        areas = self._synthetic_areas()
        split1 = split_areas_balanced(areas, val_fraction=0.15, balance_climate=True, seed=42)
        split2 = split_areas_balanced(areas, val_fraction=0.15, balance_climate=True, seed=42)

        # Riproducibilità esatta
        self.assertEqual(split1.train_areas, split2.train_areas)
        self.assertEqual(split1.val_areas, split2.val_areas)

        # Partizione completa senza overlap
        tr_set = set(split1.train_areas)
        va_set = set(split1.val_areas)
        self.assertEqual(len(tr_set & va_set), 0)
        self.assertEqual(tr_set | va_set, {a.area for a in areas})
        self.assertEqual(split1.total_samples, sum(a.n_samples for a in areas))

        # Clima con una sola area mai rimosso dal train
        self.assertIn("D01", tr_set)
        self.assertIn("Dfa", split1.train_climate_counts)
        self.assertNotIn("Dfa", split1.val_climate_counts)

        # Frazione val vicina al target 0.15
        self.assertAlmostEqual(split1.val_fraction_actual, 0.15, delta=0.03)

    def test_random_split_synthetic(self) -> None:
        areas = self._synthetic_areas()
        split = split_samples_random(areas, val_fraction=0.15, seed=42)
        self.assertEqual(split.mode, "random")
        self.assertIsNotNone(split.train_indices)
        self.assertIsNotNone(split.val_indices)
        assert split.train_indices is not None and split.val_indices is not None
        self.assertEqual(len(set(split.train_indices.tolist()) & set(split.val_indices.tolist())), 0)
        self.assertEqual(split.total_samples, sum(a.n_samples for a in areas))
        self.assertAlmostEqual(split.val_fraction_actual, 0.15, delta=0.005)

    def test_real_train_split_from_config(self) -> None:
        cfg = load_config()
        train_dir = PROJECT_ROOT / cfg["data"]["root"] / cfg["data"]["splits"]["train"]
        if not train_dir.is_dir():
            self.skipTest("DATA/ non presente nel workspace.")

        allowed = resolve_train_areas(cfg)
        self.assertIsNotNone(allowed)
        assert allowed is not None
        self.assertEqual(len(allowed), 31)

        split = make_train_val_split(cfg)
        self.assertEqual(split.mode, "area")
        self.assertEqual(len(split.train_areas) + len(split.val_areas), 31)
        self.assertEqual(set(split.train_areas) | set(split.val_areas), set(allowed))
        self.assertEqual(len(set(split.train_areas) & set(split.val_areas)), 0)
        self.assertEqual(split.total_samples, 55298)

        # Frazione complessiva molto vicina a 0.20
        self.assertAlmostEqual(split.val_fraction_actual, 0.20, delta=0.01)

        # Tutti i 6 climi delle 31 aree restano presenti nel train (incluso Dfa con 1 sola area)
        self.assertEqual(len(split.train_climate_counts), 6)
        self.assertIn("Dfa", split.train_climate_counts)
        self.assertNotIn("Dfa", split.val_climate_counts)

        # I 4 climi principali (Csa, BSk, Dfb, Cfb) devono essere ben bilanciati vicino al 20%
        for clim in ("Csa", "BSk", "Dfb", "Cfb"):
            tr = split.train_climate_counts[clim]
            va = split.val_climate_counts.get(clim, 0)
            frac = va / (tr + va)
            self.assertGreater(frac, 0.15, f"Clima {clim} sottorappresentato in val: {frac:.3f}")
            self.assertLess(frac, 0.25, f"Clima {clim} sovrarappresentato in val: {frac:.3f}")

        # Verifica modalità random sulle sole 31 aree tramite config modificata in memoria
        cfg_rand = copy.deepcopy(cfg)
        cfg_rand["data"]["val_split_by"] = "random"
        split_rand = make_train_val_split(cfg_rand)
        self.assertEqual(split_rand.total_samples, 55298)
        self.assertAlmostEqual(split_rand.val_fraction_actual, 0.20, delta=0.001)

        # Senza train_areas_file tornano tutte le 84 aree / 104699 finestre
        cfg_all = copy.deepcopy(cfg)
        cfg_all["data"]["train_areas_file"] = None
        split_all = make_train_val_split(cfg_all)
        self.assertEqual(len(split_all.train_areas) + len(split_all.val_areas), 84)
        self.assertEqual(split_all.total_samples, 104699)

    def test_load_area_list_and_resolve_train_areas(self) -> None:
        areas = load_area_list(PROJECT_ROOT / "configs" / "train_crop60_tiles.txt")
        self.assertEqual(len(areas), 31)
        self.assertIn("29SND", areas)
        self.assertIn("34TFP", areas)
        with self.assertRaises(ValueError):
            resolve_train_areas({"data": {"train_areas": ["29SND"], "train_areas_file": "configs/train_crop60_tiles.txt"}})

    def test_val_split_seed_keeps_split_fixed_across_training_seeds(self) -> None:
        areas = self._synthetic_areas()
        base_cfg = {"seed": 42, "data": {"root": "DATA", "splits": {"train": "tr"}, "val_fraction": 0.15, "val_split_by": "area", "val_balance_climate": True, "val_split_seed": 42}}
        s_a = make_train_val_split(base_cfg, area_infos=areas)
        cfg_b = copy.deepcopy(base_cfg)
        cfg_b["seed"] = 999
        s_b = make_train_val_split(cfg_b, area_infos=areas)
        self.assertEqual(s_a.train_areas, s_b.train_areas)
        self.assertEqual(s_a.val_areas, s_b.val_areas)

        # Retrocompatibilità: senza val_split_seed usa cfg["seed"].
        cfg_legacy = copy.deepcopy(base_cfg)
        del cfg_legacy["data"]["val_split_seed"]
        s_leg = make_train_val_split(cfg_legacy, area_infos=areas)
        self.assertEqual(s_leg.val_areas, s_a.val_areas)

    def test_split_areas_kfold_disjoint_and_climate_balanced(self) -> None:
        areas = self._synthetic_areas()
        # Aggiungiamo una classe davvero singleton ("Dfc") per verificare che compaia in val di esattamente 1 fold
        areas_with_singleton = [
            *areas,
            AreaInfo("AREA_SINGLETON", 180, {"Dfc": 180}),
        ]
        folds = split_areas_kfold(areas_with_singleton, n_folds=5, balance_climate=True, seed=42)
        self.assertEqual(len(folds), 5)

        all_names = {a.area for a in areas_with_singleton}
        total_samples = sum(a.n_samples for a in areas_with_singleton)
        seen_val: list[str] = []
        dfc_val_folds = 0
        for idx, sp in enumerate(folds):
            self.assertEqual(sp.mode, "area")
            self.assertEqual(sp.total_samples, total_samples)
            self.assertEqual(set(sp.train_areas) & set(sp.val_areas), set())
            self.assertEqual(set(sp.train_areas) | set(sp.val_areas), all_names)
            seen_val.extend(sp.val_areas)
            for clim in ("Csa", "BSk", "Dfb"):
                self.assertGreater(sp.train_climate_counts.get(clim, 0), 0, f"Fold {idx} senza {clim} in train")
            if "Dfc" in sp.val_climate_counts:
                dfc_val_folds += 1
            else:
                self.assertGreater(sp.train_climate_counts.get("Dfc", 0), 0)

        self.assertEqual(len(seen_val), len(all_names))
        self.assertEqual(set(seen_val), all_names)
        self.assertEqual(sum(sp.n_val for sp in folds), total_samples)
        self.assertEqual(dfc_val_folds, 1)

        # Determinismo rispetto al seed
        folds_again = split_areas_kfold(areas_with_singleton, n_folds=5, balance_climate=True, seed=42)
        self.assertEqual([f.val_areas for f in folds], [f.val_areas for f in folds_again])

        # Verifica integrazione con make_kfold_splits e make_train_val_split
        cfg = {
            "seed": 42,
            "data": {
                "root": "DATA",
                "splits": {"train": "tr"},
                "val_split_by": "area",
                "val_balance_climate": True,
                "val_split_seed": 42,
                "val_n_folds": 5,
                "val_fold": 2,
            },
        }
        folds_from_cfg = make_kfold_splits(cfg, area_infos=areas_with_singleton)
        selected = make_train_val_split(cfg, area_infos=areas_with_singleton)
        self.assertEqual(selected.val_areas, folds_from_cfg[2].val_areas)
        self.assertEqual(selected.train_areas, folds_from_cfg[2].train_areas)

        bad_cfg = copy.deepcopy(cfg)
        del bad_cfg["data"]["val_fold"]
        with self.assertRaises(ValueError):
            make_train_val_split(bad_cfg, area_infos=areas_with_singleton)

        oob_cfg = copy.deepcopy(cfg)
        oob_cfg["data"]["val_fold"] = 5
        with self.assertRaises(ValueError):
            make_train_val_split(oob_cfg, area_infos=areas_with_singleton)


if __name__ == "__main__":
    unittest.main()
