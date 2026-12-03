"""Test unitari per la valutazione (src/eval.py) e il comando `main.py eval`.

Usano batch sintetici e cartelle temporanee: non serve DATA/ e non si scrive in runs/.
Esecuzione:  python -m unittest discover tests
"""

from __future__ import annotations

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import main as cli
from src.config import load_config
from src.contract import make_dummy_batch
from src.eval import (
    _forecast_season,
    _mae_by_group,
    evaluate_split,
    persistence_mae_per_target,
    predict,
    summary_markdown,
    summary_rows,
    to_original_scale,
    write_report,
    write_summary,
)
from src.models import build_model, infer_num_features
from src.preprocessing import ArcsinhScaler


def _cfg(model_name: str = "residual_mlp") -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["model"]["name"] = model_name
    cfg["training"]["device"] = "cpu"
    return cfg


def _dummy_loader(cfg: dict, n_batches: int = 3, batch_size: int = 8) -> list[dict]:
    num_features = infer_num_features(cfg)
    return [make_dummy_batch(batch_size, num_features=num_features, seed=100 + i) for i in range(n_batches)]


def _scaler() -> ArcsinhScaler:
    return ArcsinhScaler(
        mean=np.zeros(21), var=np.ones(21),
        target_mean=[0.4, 0.3, 0.2], target_var=[0.04, 0.02, 0.03],
    )


class TestPredict(unittest.TestCase):
    def test_predict_concatenates_all_batches(self) -> None:
        cfg = _cfg()
        torch.manual_seed(0)
        model = build_model(cfg, infer_num_features(cfg))
        loader = _dummy_loader(cfg, n_batches=3, batch_size=8)
        out = predict(model, loader, "cpu")
        self.assertEqual(len(out), 24)
        self.assertEqual(out.preds.shape, (24, 3, 3, 3))
        self.assertEqual(out.target_raw.shape, (24, 3, 3))
        self.assertEqual(out.target_mask.dtype, bool)
        self.assertEqual(len(out.areas), 24)
        self.assertFalse(model.training)

    def test_empty_loader_is_an_error(self) -> None:
        cfg = _cfg()
        with self.assertRaises(ValueError):
            predict(build_model(cfg, infer_num_features(cfg)), [], "cpu")

    def test_metadata_stays_aligned_when_some_batches_have_no_dates(self) -> None:
        cfg = _cfg()
        model = build_model(cfg, infer_num_features(cfg))
        loader = _dummy_loader(cfg, n_batches=2, batch_size=2)
        loader[0]["forecast_date"] = ["2021-02-28", "2021-03-01"]
        report = predict(model, loader, include_metadata=True)
        metadata = report.metadata
        self.assertIsNotNone(metadata)
        self.assertEqual(metadata.dates, ["2021-02-28", "2021-03-01", None, None])
        np.testing.assert_array_equal(
            metadata.target_days,
            np.concatenate([batch["future_target_positions"].numpy() + 1 for batch in loader]),
        )


class TestScaleAndMase(unittest.TestCase):
    def test_inverse_scaling_matches_scaler_and_keeps_quantile_order(self) -> None:
        scaler = _scaler()
        rng = np.random.default_rng(0)
        median = rng.normal(size=(5, 3, 3))
        preds = np.stack([median - 0.3, median, median + 0.2], axis=-1)
        raw = to_original_scale(preds, scaler)
        expected = np.sinh(preds) * scaler.target_std[None, None, :, None] + scaler.target_mean[None, None, :, None]
        np.testing.assert_allclose(raw, expected, rtol=1e-10)
        self.assertTrue(np.all(np.diff(raw, axis=-1) >= 0.0))
        # Round trip: la mediana riportata in scala normalizzata torna identica.
        np.testing.assert_allclose(scaler.transform_targets(raw[..., 1]), median, rtol=1e-8, atol=1e-10)

    def test_without_scaler_is_identity(self) -> None:
        preds = np.arange(27, dtype=np.float64).reshape(1, 3, 3, 3)
        np.testing.assert_array_equal(to_original_scale(preds, None), preds)

    def test_persistence_mae_per_target_ignores_masked(self) -> None:
        target = np.array([[[1.0, 2.0, 3.0], [1.5, 2.0, 3.0], [9.0, 9.0, 9.0]]])
        mask = np.zeros_like(target, dtype=bool)
        mask[0, 2] = True  # terzo step escluso
        last_obs = np.array([[1.0, 1.0, 1.0]])
        scale = persistence_mae_per_target(target, mask, last_obs)
        np.testing.assert_allclose(scale, [0.25, 1.0, 2.0])

    def test_persistence_has_mase_one_on_its_own_data(self) -> None:
        rng = np.random.default_rng(1)
        target = rng.uniform(0.1, 0.9, size=(50, 3, 3))
        last_obs = rng.uniform(0.1, 0.9, size=(50, 3))
        mask = np.zeros_like(target, dtype=bool)
        scale = persistence_mae_per_target(target, mask, last_obs)
        preds = np.repeat(np.broadcast_to(last_obs[:, None, :], target.shape)[..., None], 3, axis=-1)
        report = evaluate_split(preds, target, mask, mase_scale=scale)
        for name in ("NDVI", "GNDVI", "EVI"):
            self.assertAlmostEqual(report["by_target"][name]["mase"], 1.0, places=10)


class TestEvaluateSplit(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(2)
        self.target = rng.uniform(0.0, 0.8, size=(40, 3, 3))
        self.mask = np.zeros_like(self.target, dtype=bool)
        self.mask[::7, 1, 0] = True
        self.preds = np.stack([self.target - 0.1, self.target, self.target + 0.1], axis=-1)
        self.areas = [f"A{i % 4}" for i in range(40)]

    def test_report_structure_and_perfect_median(self) -> None:
        report = evaluate_split(self.preds, self.target, self.mask, self.areas, mase_scale=np.array([0.05, 0.05, 0.05]))
        self.assertEqual(report["n_samples"], 40)
        self.assertEqual(report["n_valid_targets"], int((~self.mask).sum()))
        for key in ("rmse", "mae", "wmape", "mase", "pinball", "crps", "coverage_80"):
            self.assertIn(key, report["overall"])
            self.assertEqual(np.asarray(report["by_horizon_target"][key]).shape, (3, 3))
        self.assertAlmostEqual(report["overall"]["mae"], 0.0)
        self.assertAlmostEqual(report["overall"]["coverage_80"], 1.0)
        self.assertEqual(set(report["by_target"]), {"NDVI", "GNDVI", "EVI"})
        self.assertEqual(report["macro_by_area"]["n_groups"], 4)

    def test_by_target_matches_slicing(self) -> None:
        noisy = self.preds + np.random.default_rng(3).normal(scale=0.05, size=self.preds.shape[:-1])[..., None]
        report = evaluate_split(noisy, self.target, self.mask)
        for c, name in enumerate(("NDVI", "GNDVI", "EVI")):
            valid = ~self.mask[..., c]
            expected = np.abs(noisy[..., c, 1] - self.target[..., c])[valid].mean()
            self.assertAlmostEqual(report["by_target"][name]["mae"], expected, places=12)
        self.assertNotIn("macro_by_area", report)
        self.assertNotIn("mase", report["overall"])

    def test_stratified_mae_excludes_masked_targets_and_counts_observations(self) -> None:
        dates = ["2021-11-30", "2021-12-01", "2022-01-01", None]
        seasons = [_forecast_season(day) for day in dates]
        self.assertEqual(seasons, ["Autunno", "Inverno", "Inverno", "Sconosciuta"])
        target = self.target[:4]
        median = target + np.arange(4)[:, None, None]
        mask = self.mask[:4].copy()
        mask[2, :, 0] = True
        report = _mae_by_group(median, target, mask, seasons)
        self.assertEqual(report["Inverno"]["n_samples"], 2)
        self.assertEqual(report["Inverno"]["by_target"]["NDVI"]["n_valid_targets"], 3)
        self.assertAlmostEqual(report["Inverno"]["by_target"]["NDVI"]["mae"], 1.0)
        self.assertAlmostEqual(report["Inverno"]["by_target"]["GNDVI"]["mae"], 1.5)


class TestOutputs(unittest.TestCase):
    def _report(self) -> dict:
        rng = np.random.default_rng(4)
        target = rng.uniform(0.0, 0.8, size=(10, 3, 3))
        preds = np.stack([target - 0.1, target + 0.01, target + 0.1], axis=-1)
        split = evaluate_split(preds, target, np.zeros_like(target, dtype=bool), mase_scale=np.array([0.1, 0.1, 0.1]))
        return {"experiment": "exp", "model": "residual_mlp", "splits": {"id": split, "ood_s": split}}

    def test_summary_rows_and_markdown(self) -> None:
        rep = self._report()
        rows = summary_rows([rep])
        self.assertEqual(len(rows), 2 * 4)  # 2 split x (ALL + 3 indici)
        self.assertEqual({r["target"] for r in rows}, {"ALL", "NDVI", "GNDVI", "EVI"})
        md = summary_markdown([rep])
        self.assertIn("`exp`", md)
        self.assertEqual(md.count("\n"), 2 + 2)

    def test_summary_includes_climate_note_for_the_affected_split(self) -> None:
        report = self._report()
        note = "La classe climatica è sconosciuta per il 100% delle finestre."
        report["splits"]["ood_s"] = {**report["splits"]["ood_s"], "climate_note": note}
        self.assertIn(f"\n\n- `exp` / `ood_s`. {note}\n", summary_markdown([report]))

    def test_write_report_and_summary_are_valid_files(self) -> None:
        rep = self._report()
        with tempfile.TemporaryDirectory() as tmp:
            write_report(rep, Path(tmp) / "eval" / "metrics.json")
            loaded = json.loads((Path(tmp) / "eval" / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["splits"]["id"]["by_horizon_target"]["mae"]), 3)
            csv_path, md_path = write_summary([rep], Path(tmp) / "summary")
            with open(csv_path, encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 8)
            self.assertTrue(md_path.is_file())


class TestCli(unittest.TestCase):
    def test_eval_parser_accepts_arguments(self) -> None:
        args = cli._build_parser().parse_args(
            ["eval", "runs/a/best.pt", "runs/b/best.pt", "--splits", "id", "ood_s", "--device", "cpu",
             "--no-mase", "--no-plots"]
        )
        self.assertEqual(args.command, "eval")
        self.assertEqual([p.as_posix() for p in args.checkpoints], ["runs/a/best.pt", "runs/b/best.pt"])
        self.assertEqual(args.splits, ["id", "ood_s"])
        self.assertTrue(args.no_mase)
        self.assertTrue(args.no_plots)

    def test_eval_missing_checkpoint_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                cli.main(["eval", str(Path(tmp) / "missing.pt"), "--no-mase"])


if __name__ == "__main__":
    unittest.main()
