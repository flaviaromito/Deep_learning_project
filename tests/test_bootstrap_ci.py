"""Test unitari per il bootstrap per area (src/bootstrap_ci.py).

Usano predizioni sintetiche e cartelle temporanee: non serve DATA/ e non si scrive in runs/.
Esecuzione:  python -m unittest discover tests
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.bootstrap_ci import (
    area_sums,
    bootstrap_weights,
    item_crps,
    main,
    metrics_from_sums,
    run,
)
from src.contract import N_FUTURE, QUANTILES, TARGET_SHORT_NAMES
from src.metrics import metrics

N_TARGETS = len(TARGET_SHORT_NAMES)


def _synthetic_data(
    n_areas: int = 8,
    windows_per_area: int = 4,
    *,
    shift: float = 0.0,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_windows = n_areas * windows_per_area
    target = rng.uniform(0.25, 0.75, size=(n_windows, N_FUTURE, N_TARGETS)).astype(np.float32)
    last_obs = np.clip(target[:, 0, :] + rng.normal(0.0, 0.05, size=(n_windows, N_TARGETS)), -0.5, 0.9).astype(
        np.float32
    )
    noise = rng.normal(0.0, 0.03, size=(n_windows, N_FUTURE, N_TARGETS)).astype(np.float32)
    median = target + noise + shift
    preds = np.stack([median - 0.04, median, median + 0.04], axis=-1).astype(np.float32)
    areas = np.repeat([f"area_{i:02d}" for i in range(n_areas)], windows_per_area)
    return {
        "preds_raw": preds,
        "target_raw": target,
        "target_mask": np.zeros(target.shape, dtype=bool),
        "last_obs_raw": last_obs,
        "areas": areas,
        "sample_idx": np.arange(n_windows, dtype=np.int64),
    }


class TestAreaSumsAndBootstrapWeights(unittest.TestCase):
    def test_area_sums_match_official_metrics_with_masks_and_outliers(self):
        data = _synthetic_data(n_areas=6, windows_per_area=5, seed=7)
        data["target_mask"][0, 0, 0] = True
        data["target_raw"][2, 1, 1] = np.nan
        data["target_raw"][4, 2, 2] = 1.5  # escluso da |y| <= 1.0
        data["last_obs_raw"][3, 0] = np.nan

        areas, area_index = np.unique(data["areas"], return_inverse=True)
        sums = area_sums(data["preds_raw"].astype(np.float64), data, areas, area_index)
        ones = np.ones((1, len(areas)))
        got = metrics_from_sums(sums, ones)

        # Confronto diretto con src.metrics.metrics sui 3 indici.
        y_for_official = np.where(data["target_mask"], np.nan, data["target_raw"].astype(np.float64))
        official = [
            metrics(
                data["preds_raw"][:, :, c, :].astype(np.float64),
                y_for_official[:, :, c],
                data["last_obs_raw"][:, c].astype(np.float64),
                QUANTILES,
            )
            for c in range(N_TARGETS)
        ]
        self.assertAlmostEqual(float(got["mase"][0]), float(np.mean([m["mase"] for m in official])), places=10)
        self.assertAlmostEqual(float(got["crps"][0]), float(np.mean([m["crps"] for m in official])), places=10)
        self.assertAlmostEqual(
            float(got["copertura_80"][0]), float(np.mean([m["coverage"] for m in official])), places=10
        )

    def test_item_crps_matches_official_crps(self):
        rng = np.random.default_rng(11)
        preds = np.sort(rng.uniform(0.1, 0.9, size=(12, N_FUTURE, len(QUANTILES))), axis=-1)
        target = rng.uniform(0.1, 0.9, size=(12, N_FUTURE))
        naive = rng.uniform(0.1, 0.9, size=(12,))
        got = item_crps(preds, target).mean()
        official = metrics(preds, target, naive, QUANTILES)["crps"]
        self.assertAlmostEqual(float(got), float(official), places=12)

    def test_bootstrap_weights_shape_sums_and_determinism(self):
        w1 = bootstrap_weights(n_areas=10, n_boot=50, seed=123)
        w2 = bootstrap_weights(n_areas=10, n_boot=50, seed=123)
        self.assertEqual(w1.shape, (50, 10))
        np.testing.assert_array_equal(w1, w2)
        np.testing.assert_array_equal(w1.sum(axis=1), np.full(50, 10.0))


class TestBootstrapRunAndCli(unittest.TestCase):
    def _save_run(self, root: Path, name: str, data_by_split: dict[str, dict[str, np.ndarray]]) -> None:
        eval_dir = root / name / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        for split, payload in data_by_split.items():
            np.savez_compressed(eval_dir / f"predictions_{split}.npz", **payload)

    def test_run_and_cli_paired_ci_and_rejects_val(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            val_base = _synthetic_data(n_areas=6, windows_per_area=4, shift=0.0, seed=1)
            id_base = _synthetic_data(n_areas=12, windows_per_area=4, shift=0.0, seed=2)
            id_shifted = _synthetic_data(n_areas=12, windows_per_area=4, shift=0.20, seed=2)
            # Identica distribuzione di target/last_obs/areas tra modelli sullo stesso split.
            for k in ("target_raw", "target_mask", "last_obs_raw", "areas", "sample_idx"):
                id_shifted[k] = id_base[k]

            self._save_run(runs_dir, "probabilistic_persistence", {"val": val_base, "id": id_base})
            self._save_run(runs_dir, "mod_a", {"val": val_base, "id": id_shifted})
            self._save_run(runs_dir, "mod_b", {"val": val_base, "id": id_base})
            self._save_run(runs_dir, "mod_same", {"val": val_base, "id": id_base})

            fake_comparisons = [
                ("ensemble", "mod_a", True, None, False),
                ("ensemble", "mod_a", True, "probabilistic_persistence", False),
                ("ablation", "mod_a", False, "mod_b", False),
                ("seed", "mod_same", False, "mod_b", False),
            ]
            with mock.patch("src.bootstrap_ci.COMPARISONS", fake_comparisons), mock.patch(
                "src.bootstrap_ci.MODELS", {"probabilistic_persistence": ("probabilistic_persistence",)}
            ):
                rows = run(runs_dir, ["id"], n_boot=200, level=0.95, seed=0)
                out_dir = Path(tmp) / "out"
                rc = main([
                    "--runs-dir", str(runs_dir),
                    "--splits", "id",
                    "--n-boot", "200",
                    "--output-dir", str(out_dir),
                ])
                self.assertEqual(rc, 0)

            csv_path = out_dir / "bootstrap_ci.csv"
            self.assertTrue(csv_path.is_file())
            with csv_path.open(encoding="utf-8-sig") as handle:
                csv_rows = list(csv.DictReader(handle))

            self.assertEqual(len(rows), 4 * 3)
            self.assertEqual(len(csv_rows), 4 * 3)
            expected_cols = {
                "gruppo", "split", "modello", "cqr_modello", "riferimento",
                "cqr_riferimento", "metrica", "stima", "ci_basso", "ci_alto",
                "esclude_zero", "n_aree",
            }
            self.assertEqual(set(csv_rows[0].keys()), expected_cols)

            by_key = {(r["modello"], r["riferimento"], r["metrica"]): r for r in rows}
            # mod_a ha shift=+0.20 rispetto a mod_b: MASE e CRPS peggiorano chiaramente -> esclude zero.
            diff_mase = by_key[("mod_a", "mod_b", "mase")]
            self.assertTrue(diff_mase["esclude_zero"])
            self.assertGreater(diff_mase["ci_basso"], 0.0)
            # mod_a+cqr vs probabilistic_persistence (False) riflette i flag indipendenti.
            vs_pers = by_key[("mod_a", "probabilistic_persistence", "mase")]
            self.assertTrue(vs_pers["cqr_modello"])
            self.assertFalse(vs_pers["cqr_riferimento"])
            # mod_same == mod_b -> differenza esatta 0 e non esclude zero.
            same_mase = by_key[("mod_same", "mod_b", "mase")]
            self.assertAlmostEqual(same_mase["stima"], 0.0)
            self.assertFalse(same_mase["esclude_zero"])

            with self.assertRaises(SystemExit):
                main(["--runs-dir", str(runs_dir), "--splits", "val"])


if __name__ == "__main__":
    unittest.main()
