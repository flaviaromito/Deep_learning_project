"""Test unitari per il CQR condizionato sui giorni (src/cqr_days.py).

Usano predizioni sintetiche: non serve DATA/ e non si scrive in runs/.
Esecuzione:  python -m unittest discover tests
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.contract import N_FUTURE, TARGET_SHORT_NAMES
from src.cqr_days import (
    apply_binned_offsets,
    apply_scaled_offsets,
    day_bin_index,
    estimate_gamma,
    fit_binned_offsets,
    fit_scaled_offsets,
    interval_score,
    main,
    target_days,
)

N_TARGETS = len(TARGET_SHORT_NAMES)


def _synthetic(n: int = 3000, seed: int = 0) -> dict[str, np.ndarray]:
    """Errore che cresce come sqrt(giorni) e intervallo grezzo di ampiezza costante (troppo stretto a lungo)."""
    rng = np.random.default_rng(seed)
    days = rng.choice([5, 10, 15, 25, 35], size=(n, N_FUTURE)).astype(np.float64)
    median = rng.uniform(0.3, 0.7, size=(n, N_FUTURE, N_TARGETS))
    noise = rng.standard_normal((n, N_FUTURE, N_TARGETS)) * 0.02 * np.sqrt(days)[..., None]
    preds = np.stack([median - 0.05, median, median + 0.05], axis=-1)
    return {
        "preds_raw": preds,
        "target_raw": median + noise,
        "target_mask": np.zeros(median.shape, dtype=bool),
        "last_obs_raw": np.full((n, N_TARGETS), 0.5),
        "target_delta_t": days,
    }


def _coverage(preds, target, selection):
    inside = (target >= preds[..., 0]) & (target <= preds[..., -1])
    return inside[selection].mean()


class TestCqrDays(unittest.TestCase):
    def test_day_bins(self):
        days = np.array([[1, 7, 8], [14, 15, 21], [22, 28, 29]])
        np.testing.assert_array_equal(day_bin_index(days), [[0, 0, 1], [1, 2, 2], [3, 3, 4]])

    def test_target_days_prefers_target_days_and_rejects_zeros(self):
        data = _synthetic(10)
        data["target_days"] = data["target_delta_t"] + 1
        np.testing.assert_array_equal(target_days(data), data["target_days"])
        with self.assertRaises(ValueError):
            target_days({"target_delta_t": np.zeros((2, N_FUTURE))})

    def test_binned_offsets_reach_nominal_coverage_in_every_bin(self):
        cal, test = _synthetic(seed=0), _synthetic(seed=1)
        days_cal, days_test = cal["target_delta_t"], test["target_delta_t"]
        offsets = fit_binned_offsets(cal["preds_raw"], cal["target_raw"], cal["target_mask"], days_cal)
        self.assertEqual(offsets.shape, (5, N_TARGETS))
        self.assertTrue(np.all(np.diff(offsets, axis=0) > 0))
        calibrated = apply_binned_offsets(test["preds_raw"], days_test, offsets)
        bins = day_bin_index(days_test)
        for b in (0, 1, 2, 3, 4):
            cov = _coverage(calibrated, test["target_raw"], np.broadcast_to((bins == b)[..., None], bins.shape + (N_TARGETS,)))
            self.assertAlmostEqual(cov, 0.8, delta=0.03)
        np.testing.assert_array_equal(calibrated[..., 1], test["preds_raw"][..., 1])

    def test_sparse_bins_inherit_previous_offset(self):
        cal = _synthetic()
        days = np.minimum(cal["target_delta_t"], 15)
        days[:20, 0] = 30  # fascia 22–28 vuota, fascia 29+ con soli 20 campioni
        offsets = fit_binned_offsets(cal["preds_raw"], cal["target_raw"], cal["target_mask"], days, min_samples=200)
        np.testing.assert_array_equal(offsets[3], offsets[2])
        np.testing.assert_array_equal(offsets[4], offsets[3])

    def test_scaled_offsets_and_gamma(self):
        cal = _synthetic()
        days = cal["target_delta_t"]
        gamma = estimate_gamma(cal["preds_raw"], cal["target_raw"], cal["target_mask"], days)
        self.assertAlmostEqual(gamma, 0.5, delta=0.1)
        offsets = fit_scaled_offsets(cal["preds_raw"], cal["target_raw"], cal["target_mask"], days, gamma=0.5)
        self.assertEqual(offsets.shape, (N_TARGETS,))
        calibrated = apply_scaled_offsets(cal["preds_raw"], days, offsets, gamma=0.5)
        self.assertAlmostEqual(_coverage(calibrated, cal["target_raw"], np.ones(days.shape + (N_TARGETS,), bool)), 0.8, delta=0.02)
        widths = (calibrated[..., -1] - calibrated[..., 0])[..., 0]
        self.assertGreater(widths[days == 35].mean(), widths[days == 5].mean())

    def test_interval_score(self):
        lo, hi = np.array([0.0, 0.0]), np.array([1.0, 1.0])
        np.testing.assert_allclose(interval_score(lo, hi, np.array([0.5, 1.5]), alpha=0.2), [1.0, 1.0 + 10 * 0.5])

    def test_main_writes_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for split, seed in (("val", 0), ("id", 1)):
                np.savez_compressed(tmp / f"predictions_{split}.npz", **_synthetic(seed=seed))
            self.assertEqual(main([str(tmp), "--splits", "id", "--output-dir", str(tmp / "out")]), 0)
            with (tmp / "out" / "cqr_per_giorni.csv").open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            methods = {r["metodo"] for r in rows}
            self.assertTrue({"grezzo", "per_passo", "per_fascia", "per_fascia_min0", "scalato_g0.50"} <= methods)
            self.assertEqual({r["split"] for r in rows}, {"val", "id"})


if __name__ == "__main__":
    unittest.main()
