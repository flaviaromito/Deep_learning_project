"""Test delle metriche ufficiali (src/metrics.py) su casi analitici."""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.contract import FEATURE_NAMES
from src.metrics import VIS, last_observation, metrics


class TestOfficialMetrics(unittest.TestCase):
    def test_last_observation_respects_mask_and_nan(self) -> None:
        n_feat = len(FEATURE_NAMES)
        cols = [FEATURE_NAMES.index(f"target_history_avg_{v}_clear_sky") for v in VIS]

        h0 = np.zeros((4, n_feat), dtype=np.float32)
        hm0 = np.ones((4, n_feat), dtype=bool)
        # NDVI: ultimo valido all'indice 2; GNDVI: indice 3 marcato True -> prende indice 1; EVI: nessuno valido -> NaN
        h0[0, cols[0]] = 0.2
        hm0[0, cols[0]] = False
        h0[2, cols[0]] = 0.5
        hm0[2, cols[0]] = False
        h0[3, cols[0]] = np.nan

        h0[1, cols[1]] = 0.4
        hm0[1, cols[1]] = False
        h0[3, cols[1]] = 0.9
        hm0[3, cols[1]] = True  # mascherato

        histories = np.empty(1, dtype=object)
        history_masks = np.empty(1, dtype=object)
        histories[0] = h0
        history_masks[0] = hm0

        naive = last_observation(histories, history_masks, list(FEATURE_NAMES))
        self.assertEqual(naive.shape, (1, 3))
        self.assertAlmostEqual(float(naive[0, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(naive[0, 1]), 0.4, places=6)
        self.assertTrue(np.isnan(naive[0, 2]))

    def test_point_and_quantile_metrics_analytical(self) -> None:
        # 1 finestra, 3 step (2 validi, 1 NaN)
        target = np.array([[0.2, 0.6, np.nan]], dtype=np.float64)
        # pred (N=1, steps=3, Q=3) per [0.1, 0.5, 0.9]
        pred = np.array([[
            [0.1, 0.3, 0.5],   # err = +0.1
            [0.4, 0.6, 0.8],   # err = 0.0
            [0.0, 0.0, 0.0],   # ignorato (target NaN)
        ]], dtype=np.float64)
        naive = np.array([0.4], dtype=np.float64)  # naive_err: |0.2-0.4|=0.2, |0.6-0.4|=0.2 -> naive_mae = 0.2

        res = metrics(pred, target, naive, quantiles=[0.1, 0.5, 0.9])
        self.assertEqual(res["n_items"], 2)
        self.assertEqual(res["n_windows"], 1)
        self.assertAlmostEqual(res["mse"], 0.005)
        self.assertAlmostEqual(res["rmse"], math.sqrt(0.005))
        self.assertAlmostEqual(res["mae"], 0.05)
        self.assertAlmostEqual(res["wmape"], 0.1 / 0.8)
        self.assertAlmostEqual(res["naive_mae"], 0.2)
        self.assertAlmostEqual(res["mase"], 0.25)
        self.assertAlmostEqual(res["coverage"], 1.0)
        self.assertAlmostEqual(res["interval_width"], 0.4)
        self.assertAlmostEqual(res["crossing_rate"], 0.0)

        # Verifica Pinball (media sui 3 quantili) e CRPS (trapezi solo su [0.1, 0.5, 0.9] senza padding [0, 1])
        # Item 1: y=0.2, p=[0.1, 0.3, 0.5] -> d=[+0.1, -0.1, -0.3] -> rho=[0.01, 0.05, 0.03]
        #   pin1 = 0.09/3 = 0.03; crps1 = 2 * (0.5*(0.01+0.05)*0.4 + 0.5*(0.05+0.03)*0.4) = 0.056
        # Item 2: y=0.6, p=[0.4, 0.6, 0.8] -> d=[+0.2, 0.0, -0.2] -> rho=[0.02, 0.0, 0.02]
        #   pin2 = 0.04/3; crps2 = 2 * (0.5*0.02*0.4 + 0.5*0.02*0.4) = 0.016
        self.assertAlmostEqual(res["pinball_loss"], 0.5 * (0.03 + 0.04 / 3.0))
        self.assertAlmostEqual(res["crps"], 0.5 * (0.056 + 0.016))
        self.assertAlmostEqual(res["pinball_q0.10"], 0.015)
        self.assertAlmostEqual(res["pinball_q0.50"], 0.025)
        self.assertAlmostEqual(res["pinball_q0.90"], 0.025)

    def test_persistence_has_mase_one_and_crps_08_mae(self) -> None:
        rng = np.random.default_rng(7)
        target = rng.uniform(0.1, 0.9, size=(30, 3))
        naive = rng.uniform(0.1, 0.9, size=(30,))
        pred = np.repeat(naive[:, None, None], 3, axis=1)
        pred = np.repeat(pred, 3, axis=2)

        res = metrics(pred, target, naive, quantiles=[0.1, 0.5, 0.9])
        self.assertAlmostEqual(res["mase"], 1.0, places=12)
        self.assertAlmostEqual(res["crps"], 0.8 * res["mae"], places=12)
        self.assertAlmostEqual(res["pinball_loss"], 0.5 * res["mae"], places=12)

    def test_threshold_point_forecast_and_validation_errors(self) -> None:
        target = np.array([[0.5, 1.5]], dtype=np.float64)  # 1.5 escluso da threshold=1.0
        pred_q1 = np.array([[[0.3], [9.9]]], dtype=np.float64)
        naive = np.array([0.4], dtype=np.float64)

        res = metrics(pred_q1, target, naive, quantiles=[0.5], threshold=1.0)
        self.assertEqual(res["n_items"], 1)
        self.assertAlmostEqual(res["mae"], 0.2)
        self.assertAlmostEqual(res["mase"], 2.0)
        self.assertNotIn("pinball_loss", res)

        # Quantile 0.5 mancante quando Q > 1
        with self.assertRaises(ValueError):
            metrics(np.ones((1, 2, 2)), target, naive, quantiles=[0.1, 0.9])

        # Predizione non finita su item valido
        bad_pred = np.array([[[np.nan], [0.0]]], dtype=np.float64)
        with self.assertRaises(ValueError):
            metrics(bad_pred, target, naive, quantiles=[0.5])


if __name__ == "__main__":
    unittest.main()
