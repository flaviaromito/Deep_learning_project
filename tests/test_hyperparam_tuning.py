"""Test unitari per il tuning iperparametri val-only (`src/hyperparam_tuning.py`)."""

from __future__ import annotations

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.config import load_config
from src.hyperparam_tuning import (
    TUNING_FAMILIES,
    TUNING_GRID,
    _find_reusable_baseline,
    _reset_loader_generator,
    apply_overrides,
    run_tuning,
)
from src.models import build_model
from src.train import make_dummy_loaders, train


class TestHyperparamTuning(unittest.TestCase):
    def test_all_grid_configs_build_valid_models(self) -> None:
        base_cfg = load_config()
        for fam in TUNING_FAMILIES:
            self.assertIn(fam, TUNING_GRID)
            self.assertIn("H0_default", TUNING_GRID[fam])
            for cid, overrides in TUNING_GRID[fam].items():
                cfg = apply_overrides(base_cfg, fam, seed=42, overrides=overrides)
                model = build_model(cfg)
                self.assertIsNotNone(model, msg=f"Fallita build_model per {fam}/{cid}")

    def test_dummy_end_to_end_and_resume_skips_completed(self) -> None:
        base_cfg = copy.deepcopy(load_config())
        # Rende velocissima l'esecuzione del dummy test per GBDT.
        base_cfg["model"]["params"]["gbdt"]["max_iter"] = 6
        base_cfg["model"]["params"]["gbdt"]["min_samples_leaf"] = 2
        base_cfg["model"]["params"]["gbdt"]["n_jobs"] = 1

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "runs_tuning"
            rep_dir = root / "report_tuning"

            all_recs, confirm_rows = run_tuning(
                base_cfg,
                families=("gbdt",),
                stage="all",
                screen_seed=42,
                confirm_seeds=(42, 43),
                output_dir=out_dir,
                report_dir=rep_dir,
                dummy=True,
                verbose=False,
            )

            self.assertGreaterEqual(len(all_recs), len(TUNING_GRID["gbdt"]))
            self.assertTrue((rep_dir / "tuning_val.csv").is_file())
            self.assertTrue((rep_dir / "tuning_val.json").is_file())
            self.assertTrue((rep_dir / "tuning_confirm_val.csv").is_file())
            for cid in TUNING_GRID["gbdt"]:
                self.assertTrue((out_dir / "gbdt" / cid / "seed42" / "metrics_val.json").is_file())

            with (rep_dir / "tuning_val.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), len(all_recs))
            for row in rows:
                self.assertEqual(row["family"], "gbdt")
                self.assertEqual(row["status"], "COMPLETED")
                self.assertTrue(float(row["val_pinball"]) >= 0.0)

            # Seconda esecuzione con resume=True: non deve riaddestrare nessun modello.
            with patch("src.hyperparam_tuning.train") as mock_train:
                all_recs_2, confirm_rows_2 = run_tuning(
                    base_cfg,
                    families=("gbdt",),
                    stage="all",
                    screen_seed=42,
                    confirm_seeds=(42, 43),
                    output_dir=out_dir,
                    report_dir=rep_dir,
                    dummy=True,
                    resume=True,
                    verbose=False,
                )
                mock_train.assert_not_called()
            self.assertEqual(len(all_recs_2), len(all_recs))
            self.assertEqual(len(confirm_rows_2), len(confirm_rows))

    def test_strict_val_only_anti_leakage_never_loads_test_splits(self) -> None:
        base_cfg = copy.deepcopy(load_config())
        base_cfg["training"]["epochs"] = 1
        base_cfg["model"]["params"]["residual_mlp"]["hidden_dim"] = 16
        train_loader, val_loader = make_dummy_loaders(base_cfg, n_train_batches=2, n_val_batches=1, batch_size=8, seed=1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch(
                "src.hyperparam_tuning.build_dataloaders",
                return_value={"train": train_loader, "val": val_loader},
            ) as mock_build:
                run_tuning(
                    base_cfg,
                    families=("residual_mlp",),
                    stage="screen",
                    screen_seed=42,
                    output_dir=root / "runs_tuning",
                    report_dir=root / "report_tuning",
                    baseline_root=None,
                    reuse_baseline=False,
                    dummy=False,
                    verbose=False,
                )
                mock_build.assert_called_once()
                _, kwargs = mock_build.call_args
                self.assertEqual(tuple(kwargs["splits"]), ("train", "val"))
                for forbidden in ("id", "ood_s", "ood_t"):
                    self.assertNotIn(forbidden, kwargs["splits"])

        # Verifica anche staticamente che nessun split di test venga mai richiesto nel sorgente.
        src_text = (Path(__file__).resolve().parent.parent / "src" / "hyperparam_tuning.py").read_text(encoding="utf-8")
        self.assertIn('splits=("train", "val")', src_text)

    def test_reuse_baseline_matches_exact_config_and_rejects_mismatch(self) -> None:
        base_cfg = copy.deepcopy(load_config())
        base_cfg["training"]["epochs"] = 1
        base_cfg["model"]["params"]["residual_mlp"]["hidden_dim"] = 16
        train_loader, val_loader = make_dummy_loaders(base_cfg, n_train_batches=2, n_val_batches=1, batch_size=8, seed=2)

        with tempfile.TemporaryDirectory() as tmp:
            base_runs = Path(tmp) / "runs"
            cfg_h0 = apply_overrides(base_cfg, "residual_mlp", seed=42, overrides={})
            train(cfg_h0, train_loader, val_loader, output_dir=base_runs / "residual_mlp_seed42", save=True, verbose=False)

            found = _find_reusable_baseline("residual_mlp", 42, cfg_h0, base_runs)
            self.assertIsNotNone(found)

            cfg_diff_param = apply_overrides(
                base_cfg, "residual_mlp", seed=42, overrides={"model.params.residual_mlp.hidden_dim": 32}
            )
            self.assertIsNone(_find_reusable_baseline("residual_mlp", 42, cfg_diff_param, base_runs))

            cfg_diff_seed = apply_overrides(base_cfg, "residual_mlp", seed=43, overrides={})
            self.assertIsNone(_find_reusable_baseline("residual_mlp", 43, cfg_diff_seed, base_runs))

    def test_reset_loader_generator_eliminates_rng_drift(self) -> None:
        ds = torch.utils.data.TensorDataset(torch.arange(20))
        gen = torch.Generator().manual_seed(42)
        loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True, generator=gen)

        _reset_loader_generator(loader, 42)
        order_first = [batch[0].tolist() for batch in loader]

        # Avanza lo stato del generatore simulando epoche precedenti.
        _ = [batch[0].tolist() for batch in loader]
        order_drifted = [batch[0].tolist() for batch in loader]
        self.assertNotEqual(order_first, order_drifted)

        _reset_loader_generator(loader, 42)
        order_reset = [batch[0].tolist() for batch in loader]
        self.assertEqual(order_first, order_reset)

        _reset_loader_generator(loader, 43)
        order_other_seed = [batch[0].tolist() for batch in loader]
        self.assertNotEqual(order_first, order_other_seed)

        # Loader senza generatore (es. lista dummy) non deve sollevare errori.
        _reset_loader_generator([], 42)


if __name__ == "__main__":
    unittest.main()
