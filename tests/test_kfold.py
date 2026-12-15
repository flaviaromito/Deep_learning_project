"""Test unitari e di integrazione per la validazione K-Fold geografica (src/kfold.py)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.contract import N_FUTURE, N_QUANTILES, N_TARGETS
from src.eval import run_bundle_test
from src.kfold import (
    _create_dummy_dataset,
    audit_kfold_splits,
    evaluate_kfold_ensemble,
    fit_simplex_ensemble_weights,
    train_kfold_models,
    write_kfold_audit,
)
from src.preprocessing import AreaInfo, make_kfold_splits, resolve_train_areas, split_areas_kfold


class TestKFoldAuditAndWeights(unittest.TestCase):
    def test_audit_passes_and_rejects_overlap(self) -> None:
        areas = [
            AreaInfo(f"A{i}", 100 + i * 10, {"Csa" if i % 2 == 0 else "Dfb": 100 + i * 10})
            for i in range(6)
        ]
        splits = split_areas_kfold(areas, n_folds=3, balance_climate=True, seed=42)
        audit = audit_kfold_splits(splits, expected_areas=[a.area for a in areas])
        self.assertEqual(audit["status"], "PASS")
        self.assertEqual(audit["n_folds"], 3)
        self.assertEqual(audit["total_oof_samples"], audit["total_samples"])

        # Corrompiamo uno split introducendo overlap train/val -> deve fallire
        bad_first = type(splits[0])(
            mode=splits[0].mode,
            seed=splits[0].seed,
            target_val_fraction=splits[0].target_val_fraction,
            balance_climate=splits[0].balance_climate,
            train_areas=splits[0].train_areas + (splits[0].val_areas[0],),
            val_areas=splits[0].val_areas,
            n_train=splits[0].n_train,
            n_val=splits[0].n_val,
            train_climate_counts=splits[0].train_climate_counts,
            val_climate_counts=splits[0].val_climate_counts,
        )
        with self.assertRaises(ValueError):
            audit_kfold_splits((bad_first, *splits[1:]))

    def test_fit_simplex_ensemble_weights_recovers_oracle_model(self) -> None:
        rng = np.random.default_rng(7)
        n = 120
        target = rng.uniform(-0.5, 0.8, size=(n, N_FUTURE, N_TARGETS)).astype(np.float64)
        mask = np.zeros_like(target, dtype=bool)

        # Modello A molto vicino al target, modello B molto rumoroso, modello C intermedio
        med_a = target + rng.normal(0.0, 0.005, size=target.shape)
        med_b = target + rng.normal(0.0, 0.250, size=target.shape)
        med_c = target + rng.normal(0.0, 0.050, size=target.shape)

        def _make_q(med: np.ndarray, spread: float) -> np.ndarray:
            return np.stack([med - spread, med, med + spread], axis=-1)

        oof = {
            "fam_a": _make_q(med_a, 0.01),
            "fam_b": _make_q(med_b, 0.30),
            "fam_c": _make_q(med_c, 0.06),
        }
        weights = fit_simplex_ensemble_weights(oof, target, mask)
        self.assertEqual(set(weights), {"fam_a", "fam_b", "fam_c"})
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)
        self.assertTrue(all(w >= 0.0 for w in weights.values()))
        self.assertGreater(weights["fam_a"], 0.85)
        self.assertLess(weights["fam_b"], 0.05)


class TestKFoldEndToEndSynthetic(unittest.TestCase):
    def test_kfold_train_eval_cqr_and_bundle_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _create_dummy_dataset(root / "DATA", n_areas=5, n_samples_per_area=12)
            cfg["model"]["params"]["gbdt"]["max_iter"] = 6
            cfg["model"]["params"]["gbdt"]["min_samples_leaf"] = 2
            cfg["model"]["params"]["gbdt"]["n_jobs"] = 1
            cfg["training"]["epochs"] = 1

            out_dir = root / "runs_kfold"
            bundle_dir = root / "bundle_kfold"
            families = ("residual_mlp", "gbdt")

            splits_meta = make_kfold_splits(cfg, n_folds=3, project_root=root)
            audit = write_kfold_audit(splits_meta, out_dir, expected_areas=resolve_train_areas(cfg))
            self.assertEqual(audit["status"], "PASS")

            ckpts = train_kfold_models(
                cfg,
                families=families,
                n_folds=3,
                output_dir=out_dir,
                resume=True,
                project_root=root,
                verbose=False,
            )
            self.assertEqual(len(ckpts), 6)

            # Seconda chiamata con resume=True non deve fallire e deve riusare tutti i 6 checkpoint
            ckpts_resumed = train_kfold_models(
                cfg,
                families=families,
                n_folds=3,
                output_dir=out_dir,
                resume=True,
                project_root=root,
                verbose=False,
            )
            self.assertEqual(ckpts, ckpts_resumed)

            payload = evaluate_kfold_ensemble(
                cfg,
                splits_meta,
                families=families,
                n_folds=3,
                output_dir=out_dir,
                test_splits=("id", "ood_s", "ood_t"),
                device="cpu",
                batch_size=8,
                save_preds=True,
                make_plots=False,
                export_bundle_dir=bundle_dir,
                project_root=root,
                verbose=False,
            )

            self.assertIn("exported_bundle", payload)
            self.assertTrue((out_dir / "summary.csv").is_file())
            self.assertTrue((out_dir / "summary.md").is_file())
            self.assertTrue((out_dir / "kfold_results.json").is_file())
            self.assertTrue((bundle_dir / "manifest.json").is_file())

            manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["members"]), 6)
            self.assertEqual(len(manifest["member_weights"]), 6)
            self.assertAlmostEqual(sum(manifest["member_weights"]), 1.0, places=6)

            # Verifica che il bundle esportato si valuti senza DATA/train_*
            test_out = root / "bundle_test_out"
            bundle_res = run_bundle_test(
                root / "DATA" / "val_chopped_multi_output_clear_sky",
                bundle_dir=bundle_dir,
                device="cpu",
                batch_size=8,
                output_dir=test_out,
                make_plots=False,
                project_root=root,
                verbose=False,
            )
            self.assertTrue(np.isfinite(bundle_res["cqr"]["splits"]["test"]["overall"]["mase"]))

            # Confronto esatto tra la valutazione del bundle su id e quella di evaluate_kfold_ensemble
            chosen_name = payload["exported_bundle"]["ensemble_name"]
            chosen_mode = payload["exported_bundle"]["cqr_mode"]
            metrics_file = "metrics_cqr_days.json" if chosen_mode == "by_days" else "metrics_cqr.json"
            kfold_rep = json.loads((out_dir / chosen_name / metrics_file).read_text(encoding="utf-8"))
            self.assertAlmostEqual(
                bundle_res["cqr"]["splits"]["test"]["overall"]["mae"],
                kfold_rep["splits"]["id"]["overall"]["mae"],
                places=6,
            )
            self.assertAlmostEqual(
                bundle_res["cqr"]["splits"]["test"]["overall"]["coverage"],
                kfold_rep["splits"]["id"]["overall"]["coverage"],
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
