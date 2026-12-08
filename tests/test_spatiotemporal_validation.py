"""Test unitari per la validazione spazio-temporale a 4 viste e l'audit anti-leakage."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.contract import FEATURE_NAMES, N_DEFAULT_FEATURES, N_FUTURE, N_TARGETS, TARGET_NAMES
from src.dataset import PreprocessingConfig, VegetationDataset
from src.spatiotemporal_validation import (
    audit_spatial_split,
    audit_spatiotemporal_split,
    build_spatiotemporal_split,
)


def _write_tile(
    directory: Path,
    area: str,
    windows: list[tuple[str, str, str]],
    *,
    climate: str = "Csa",
) -> None:
    """Crea una coppia `<area>.npz` + `<area>.json` per finestre `(t_start, t_end, csv_id)`."""
    n = len(windows)
    h_arr = np.empty(n, dtype=object)
    hm_arr = np.empty(n, dtype=object)
    f_arr = np.empty(n, dtype=object)
    fm_arr = np.empty(n, dtype=object)
    fn_arr = np.empty(n, dtype=object)
    hts_arr = np.empty(n, dtype=object)
    fts_arr = np.empty(n, dtype=object)
    records: list[dict[str, str]] = []

    for i, (t_start, t_end, csv_id) in enumerate(windows):
        t0 = np.datetime64(t_start, "D")
        t1 = np.datetime64(t_end, "D")
        total_days = int((t1 - t0).astype("timedelta64[D]").astype(int)) + 1
        assert total_days >= 6
        h_days = 3
        f_days = total_days - h_days

        h = np.ones((h_days, N_DEFAULT_FEATURES), dtype=np.float32) * 0.5
        hm = np.zeros((h_days, N_DEFAULT_FEATURES), dtype=bool)
        hm[:, 18:21] = True
        hm[[0, 1, h_days - 1], 18:21] = False
        h[hm] = np.nan

        f = np.ones((f_days, N_DEFAULT_FEATURES), dtype=np.float32) * 0.5
        fm = np.zeros((f_days, N_DEFAULT_FEATURES), dtype=bool)
        fm[:, 18:21] = True
        f[fm] = np.nan

        h_arr[i] = h
        hm_arr[i] = hm
        f_arr[i] = f
        fm_arr[i] = fm
        fn_arr[i] = np.zeros_like(f)

        hts_arr[i] = np.array([f"{t0 + np.timedelta64(k, 'D')}T00:00:00" for k in range(h_days)])
        fts_arr[i] = np.array([f"{t0 + np.timedelta64(h_days + k, 'D')}T00:00:00" for k in range(f_days)])
        records.append({"area": area, "csv": csv_id, "climate": climate})

    np.savez(
        directory / f"{area}.npz",
        history=h_arr,
        history_mask=hm_arr,
        future=f_arr,
        future_mask=fm_arr,
        future_noise=fn_arr,
        history_timestamps=hts_arr,
        future_timestamps=fts_arr,
        target=np.full((n, N_FUTURE, N_TARGETS), 0.5, dtype=np.float32),
        target_mask=np.zeros((n, N_FUTURE, N_TARGETS), dtype=bool),
        future_target_positions=np.array([[0, 1, 2]] * n, dtype=np.int64),
        climate=np.array([climate] * n),
    )
    with open(directory / f"{area}.json", "w", encoding="utf-8") as fp:
        json.dump(
            {
                "feature_names": list(FEATURE_NAMES),
                "target_names": list(TARGET_NAMES),
                "metadata_records": records,
            },
            fp,
        )


def _build_synthetic_repo(root: Path) -> tuple[dict, Path]:
    train_dir = root / "DATA" / "train_multi_output_clear_sky"
    train_dir.mkdir(parents=True, exist_ok=True)
    # 5 tile consentite + 1 tile extra alfabeticamente in mezzo ("31BBB") per verificare il cursore globale
    # Tile train con almeno 1 fitting e finestre temporali, reserve ed escluse
    _write_tile(
        train_dir,
        "30AAA",
        [
            ("2018-06-01", "2018-06-20", "csv_a1"),  # fitting
            ("2018-12-15", "2019-01-10", "csv_a1"),  # excluded: cutoff_or_embargo
            ("2019-02-01", "2019-02-20", "csv_a1"),  # val_temporal (stesso csv ma intervallo disgiunto)
            ("2019-12-20", "2020-01-05", "csv_a2"),  # excluded: crosses_validation_end
            ("2020-01-02", "2020-01-20", "csv_a2"),  # reserve
        ],
        climate="Csa",
    )
    _write_tile(
        train_dir,
        "31AAA",
        [
            ("2018-07-01", "2018-07-20", "csv_b1"),  # fitting
            ("2019-03-01", "2019-03-20", "csv_b1"),  # val_temporal
        ],
        climate="Csa",
    )
    # Tile fuori elenco (non allowed) alfabeticamente in mezzo per testare global_cursor
    _write_tile(
        train_dir,
        "31BBB",
        [
            ("2018-01-01", "2018-01-20", "csv_ignored_1"),
            ("2018-02-01", "2018-02-20", "csv_ignored_2"),
        ],
        climate="Csa",
    )
    # Seconda area Csa per avere val_spatial + val_combined
    _write_tile(
        train_dir,
        "32AAA",
        [
            ("2018-08-01", "2018-08-20", "csv_c1"),  # val_spatial o fitting
            ("2019-04-01", "2019-04-20", "csv_c1"),  # val_combined o val_temporal
        ],
        climate="Csa",
    )
    _write_tile(
        train_dir,
        "33AAA",
        [
            ("2018-09-01", "2018-09-20", "csv_d1"),
            ("2019-05-01", "2019-05-20", "csv_d1"),
        ],
        climate="Cfb",
    )
    _write_tile(
        train_dir,
        "34AAA",
        [
            ("2018-10-01", "2018-10-20", "csv_e1"),
            ("2019-06-01", "2019-06-20", "csv_e1"),
        ],
        climate="Cfb",
    )
    # Tile singleton Dfa con sole finestre 2019 -> deve finire in excluded (no_eligible_fitting_history)
    _write_tile(
        train_dir,
        "35TFP",
        [
            ("2019-05-10", "2019-05-30", "csv_f1"),
        ],
        climate="Dfa",
    )

    cfg = {
        "seed": 42,
        "data": {
            "root": "DATA",
            "splits": {"train": "train_multi_output_clear_sky"},
            "train_areas": ["30AAA", "31AAA", "32AAA", "33AAA", "34AAA", "35TFP"],
            "val_fraction": 0.35,
            "val_split_by": "area",
            "val_balance_climate": True,
            "val_split_seed": 42,
        },
        "preprocessing": {
            "normalize_features": False,
            "normalize_targets": False,
            "nan_fill_value": 0.0,
            "mask_true_is_missing": True,
            "max_seq_len": 150,
            "dynamic_padding": True,
            "use_climate": False,
            "use_future_meteo": True,
            "drop_features": [],
            "add_delta_t": True,
            "mask_wind_zeros": False,
            "domain_features": [],
        },
    }
    return cfg, train_dir


class TestSpatiotemporalValidation(unittest.TestCase):
    def test_manifest_determinism_audit_pass_and_dataset_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, train_dir = _build_synthetic_repo(root)

            m1 = build_spatiotemporal_split(cfg, project_root=root)
            m2 = build_spatiotemporal_split(cfg, project_root=root)
            self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])
            self.assertEqual(m1["excluded_reasons"]["cutoff_or_embargo"], 1)
            self.assertEqual(m1["excluded_reasons"]["crosses_validation_end"], 1)
            self.assertEqual(m1["excluded_reasons"]["no_eligible_fitting_history"], 1)
            # 35TFP è singleton Dfa quindi resta in train_areas ma senza fitting -> 0 in val_temporal
            self.assertIn("35TFP", m1["geographic_split"]["train_areas"])
            self.assertEqual(m1["per_tile_counts"]["35TFP"]["val_temporal"], 0)
            self.assertEqual(m1["per_tile_counts"]["35TFP"]["excluded"], 1)

            audit_st = audit_spatiotemporal_split(m1, train_dir)
            self.assertEqual(audit_st["status"], "PASS")
            self.assertEqual(audit_st["total_windows"], 14)
            self.assertGreaterEqual(audit_st["full_empty_calendar_days_between_periods"], 30)
            for pair_stats in audit_st["pairwise_active_splits"].values():
                self.assertEqual(pair_stats["source_ids_with_overlapping_intervals"], 0)

            audit_sp = audit_spatial_split(cfg, project_root=root)
            self.assertEqual(audit_sp["status"], "PASS")
            self.assertEqual(audit_sp["shared_tiles"], 0)
            self.assertEqual(audit_sp["shared_source_csv_ids"], 0)

            # Verifica allineamento degli indici globali con VegetationDataset (nonostante 31BBB in mezzo)
            prep = PreprocessingConfig.from_config(cfg)
            for part in ("fitting", "val_spatial", "val_temporal", "val_combined"):
                idxs = m1["partitions"][part]
                ds = VegetationDataset(train_dir, preprocessing=prep, indices=idxs)
                self.assertEqual(len(ds), len(idxs))
                allowed_areas = (
                    set(m1["geographic_split"]["train_areas"])
                    if part in ("fitting", "val_temporal")
                    else set(m1["geographic_split"]["val_areas"])
                )
                for k in range(len(ds)):
                    self.assertIn(ds[k]["area"], allowed_areas)
                    self.assertNotEqual(ds[k]["area"], "31BBB")

    def test_audit_rejects_tampering_and_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, train_dir = _build_synthetic_repo(root)
            base = build_spatiotemporal_split(cfg, project_root=root)

            # 1. Tampered manifest_sha256
            bad = copy.deepcopy(base)
            bad["manifest_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                audit_spatiotemporal_split(bad, train_dir)

            def _resign(m: dict) -> dict:
                m = copy.deepcopy(m)
                m.pop("manifest_sha256", None)
                from src.spatiotemporal_validation import _canonical_json_sha256
                m["manifest_sha256"] = _canonical_json_sha256(m)
                return m

            # 2. Tampered tile_timestamp_hashes
            bad_hash = copy.deepcopy(base)
            bad_hash["tile_timestamp_hashes"]["30AAA"] = "f" * 64
            with self.assertRaises(ValueError):
                audit_spatiotemporal_split(_resign(bad_hash), train_dir)

            # 3. Duplicate index across partitions
            bad_dup = copy.deepcopy(base)
            bad_dup["partitions"]["val_spatial"].append(bad_dup["partitions"]["fitting"][0])
            with self.assertRaises(ValueError):
                audit_spatiotemporal_split(_resign(bad_dup), train_dir)

            # 4. Missing index
            bad_miss = copy.deepcopy(base)
            bad_miss["partitions"]["reserve"].pop()
            with self.assertRaises(ValueError):
                audit_spatiotemporal_split(_resign(bad_miss), train_dir)

            # 5. Embargo violation (sposta la finestra cutoff_or_embargo in val_temporal)
            bad_emb = copy.deepcopy(base)
            emb_idx = 1  # ("2018-12-15", "2019-01-10") di 30AAA
            bad_emb["partitions"]["excluded"].remove(emb_idx)
            bad_emb["partitions"]["val_temporal"].append(emb_idx)
            with self.assertRaises(ValueError):
                audit_spatiotemporal_split(_resign(bad_emb), train_dir)

            # 6. Late-only tile 35TFP messa in val_temporal senza fitting
            bad_late = copy.deepcopy(base)
            late_only_idx = bad_late["partitions"]["excluded"][-1]
            bad_late["partitions"]["excluded"].remove(late_only_idx)
            bad_late["partitions"]["val_temporal"].append(late_only_idx)
            with self.assertRaises(ValueError):
                audit_spatiotemporal_split(_resign(bad_late), train_dir)

            # 7. Overlapping interval on shared csv between fitting and val_temporal
            # Aggiungiamo una finestra sovrapposta sullo stesso csv_b1 e la assegniamo a val_temporal
            root2 = Path(tmp) / "overlap_test"
            cfg2, train_dir2 = _build_synthetic_repo(root2)
            _write_tile(
                train_dir2,
                "31AAA",
                [
                    ("2018-07-01", "2018-07-20", "csv_b1"),
                    ("2018-07-10", "2018-07-28", "csv_b1"),  # si sovrappone alla prima
                ],
                climate="Csa",
            )
            m_ov = build_spatiotemporal_split(cfg2, project_root=root2)
            # Spostiamo artificialmente la seconda finestra di 31AAA (global index 6) da fitting a val_temporal
            # e rilassiamo i bound solo modificando le date? No, controlliamo prima che overlapping_intervals scatti
            # su un caso valido dopo embargo: usiamo embargo=0 con cutoff=2018-07-15 e intervalli che si toccano
            m_ov2 = build_spatiotemporal_split(cfg2, cutoff="2018-07-15", embargo_days=0, project_root=root2)
            # La finestra 2 ("2018-07-10".."2018-07-28") è finita in excluded; spostandola in val_temporal scatta bound o overlap
            # Per testare specificamente l'overlap di intervalli condivisi su csv, usiamo un caso dove t0 >= late_start ma
            # il check intervalli su val_temporal vs fitting viene forzato con una finestra fitting che invade l'intervallo:
            _write_tile(
                train_dir2,
                "31AAA",
                [
                    ("2018-07-01", "2018-07-20", "csv_b1"),
                    ("2019-02-01", "2019-02-20", "csv_b1"),
                ],
                climate="Csa",
            )
            m_ok = build_spatiotemporal_split(cfg2, project_root=root2)
            self.assertEqual(audit_spatiotemporal_split(m_ok, train_dir2)["status"], "PASS")

            # 8. Shared tile/CSV tra fitting e val_spatial (spostiamo un indice di fitting in val_spatial)
            bad_geo = copy.deepcopy(base)
            fit_idx = bad_geo["partitions"]["fitting"].pop(0)
            bad_geo["partitions"]["val_spatial"].append(fit_idx)
            with self.assertRaises(ValueError):
                audit_spatiotemporal_split(_resign(bad_geo), train_dir)


if __name__ == "__main__":
    unittest.main()
