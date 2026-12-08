"""Test unitari per la loss (src/losses.py) e i componenti comuni dei modelli (src/models/common.py).

Tutti i test usano dati sintetici o il dummy batch del contratto: non serve DATA/.
Esecuzione:  python -m unittest discover tests
"""

from __future__ import annotations

import unittest

import torch

from src.config import load_config
from src.contract import N_DEFAULT_FEATURES, make_dummy_batch, validate_predictions
from src.losses import PinballLoss, build_loss, index_coupling_penalty, pinball_loss
from src.models.common import (
    TREND_FEATURE_DIM,
    ContinuousTimeEncoding,
    MonotonicQuantileHead,
    build_step_features,
    extract_clear_sky_trends,
    step_feature_dim,
)


class TestPinballLoss(unittest.TestCase):
    """Correttezza numerica e gestione delle maschere della Pinball Loss."""

    @staticmethod
    def _single_value(pred: float, true: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Un solo campione/step/indice, con lo stesso valore previsto per i 3 quantili."""
        preds = torch.full((1, 1, 1, 3), pred)
        target = torch.full((1, 1, 1), true)
        return preds, target

    def test_asymmetry_matches_hand_computation(self) -> None:
        # Valore vero 0.5. Per ogni quantile tau:
        #   sottostima di 0.1 (pred 0.4) -> costo tau * 0.1
        #   sovrastima di 0.1 (pred 0.6) -> costo (1 - tau) * 0.1
        preds, target = self._single_value(0.4, 0.5)
        per_q = pinball_loss(preds, target, reduction="none")[0, 0, 0]
        torch.testing.assert_close(per_q, torch.tensor([0.01, 0.05, 0.09]))

        preds, target = self._single_value(0.6, 0.5)
        per_q = pinball_loss(preds, target, reduction="none")[0, 0, 0]
        torch.testing.assert_close(per_q, torch.tensor([0.09, 0.05, 0.01]))

        # La media sui 3 quantili vale (0.01 + 0.05 + 0.09) / 3 = 0.05 in entrambi i casi.
        torch.testing.assert_close(pinball_loss(preds, target), torch.tensor(0.05))

    def test_perfect_prediction_has_zero_loss(self) -> None:
        target = torch.rand(4, 3, 3)
        preds = target.unsqueeze(-1).expand(-1, -1, -1, 3).clone()
        self.assertEqual(pinball_loss(preds, target).item(), 0.0)

    def test_masked_targets_are_ignored(self) -> None:
        torch.manual_seed(0)
        preds = torch.randn(2, 3, 3, 3, requires_grad=True)
        target = torch.randn(2, 3, 3)
        mask = torch.zeros(2, 3, 3, dtype=torch.bool)
        mask[0, 1, 2] = True  # un target mancante

        reference = pinball_loss(preds, target, target_mask=mask)

        # Mettiamo un valore assurdo (e anche NaN) nella posizione mascherata:
        # la loss non deve cambiare e non deve diventare NaN.
        corrupted = target.clone()
        corrupted[0, 1, 2] = float("nan")
        loss = pinball_loss(preds, corrupted, target_mask=mask)
        torch.testing.assert_close(loss, reference)

        # Il gradiente sulle predizioni del target mascherato è esattamente 0.
        loss.backward()
        self.assertTrue(torch.isfinite(preds.grad).all())
        self.assertTrue(torch.all(preds.grad[0, 1, 2] == 0))
        self.assertTrue(torch.any(preds.grad[0, 0, 0] != 0))

    def test_mean_uses_only_valid_elements(self) -> None:
        preds, target = self._single_value(0.4, 0.5)
        # Due indici: il primo valido, il secondo mascherato con un errore enorme.
        preds = torch.cat([preds, torch.full((1, 1, 1, 3), 100.0)], dim=2)
        target = torch.cat([target, torch.zeros(1, 1, 1)], dim=2)
        mask = torch.tensor([[[False, True]]])
        # La media deve contare solo i 3 elementi validi -> 0.05, non 0.025.
        torch.testing.assert_close(pinball_loss(preds, target, target_mask=mask), torch.tensor(0.05))

    def test_all_masked_returns_zero_with_graph(self) -> None:
        preds = torch.randn(2, 3, 3, 3, requires_grad=True)
        target = torch.randn(2, 3, 3)
        mask = torch.ones(2, 3, 3, dtype=torch.bool)
        loss = pinball_loss(preds, target, target_mask=mask)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()  # non deve sollevare errori
        self.assertTrue(torch.all(preds.grad == 0))

    def test_shape_errors_are_explicit(self) -> None:
        with self.assertRaises(ValueError):
            pinball_loss(torch.zeros(2, 3, 3), torch.zeros(2, 3, 3))  # preds senza asse quantili
        with self.assertRaises(ValueError):
            pinball_loss(torch.zeros(2, 3, 3, 3), torch.zeros(2, 3))  # target con shape errata
        with self.assertRaises(ValueError):
            pinball_loss(torch.zeros(2, 3, 3, 2), torch.zeros(2, 3, 3))  # 2 quantili invece di 3
        with self.assertRaises(ValueError):
            PinballLoss(quantiles=(0.9, 0.5, 0.1))  # quantili non crescenti

    def test_module_and_factory_match_function(self) -> None:
        batch = make_dummy_batch(batch_size=4)
        preds = torch.randn(4, 3, 3, 3)
        expected = pinball_loss(preds, batch["target"], target_mask=batch["target_mask"])

        criterion = build_loss(load_config())
        self.assertIsInstance(criterion, PinballLoss)
        torch.testing.assert_close(criterion(preds, batch["target"], batch["target_mask"]), expected)

        with self.assertRaises(ValueError):
            build_loss({"training": {"loss": "loss_inesistente"}})

    def test_sample_weights_hand_computation_and_validation(self) -> None:
        # Campione 0 (err=-0.1 -> pinball=0.05) con peso 3.0; campione 1 (err=-0.5 -> pinball=0.25) con peso 1.0.
        # Media pesata = (3.0 * 0.05 + 1.0 * 0.25) / (3.0 + 1.0) = 0.40 / 4.0 = 0.10.
        preds = torch.tensor([[[[0.4, 0.4, 0.4]]], [[[0.0, 0.0, 0.0]]]])
        target = torch.tensor([[[0.5]], [[0.5]]])
        weights = torch.tensor([3.0, 1.0])
        torch.testing.assert_close(
            pinball_loss(preds, target, sample_weights=weights),
            torch.tensor(0.10),
        )
        # Pesi uniformi devono coincidere con sample_weights=None anche con maschera.
        mask = torch.tensor([[[False]], [[False]]])
        torch.testing.assert_close(
            pinball_loss(preds, target, target_mask=mask, sample_weights=torch.tensor([2.5, 2.5])),
            pinball_loss(preds, target, target_mask=mask),
        )

        # Validazione input invalidi.
        with self.assertRaises(ValueError):
            pinball_loss(preds, target, sample_weights=torch.tensor([1.0]))
        with self.assertRaises(ValueError):
            pinball_loss(preds, target, sample_weights=torch.tensor([-1.0, 1.0]))
        with self.assertRaises(ValueError):
            pinball_loss(preds, target, sample_weights=torch.tensor([float("nan"), 1.0]))

    def test_pinball_module_with_sample_weights_and_coupling(self) -> None:
        batch = make_dummy_batch(batch_size=4)
        preds = torch.randn(4, 3, 3, 3, requires_grad=True)
        weights = torch.tensor([0.5, 1.0, 1.5, 1.0])
        crit = PinballLoss(coupling_weight=0.1)
        loss = crit(
            preds,
            batch["target"],
            batch["target_mask"],
            last_obs=batch["last_obs"],
            sample_weights=weights,
        )
        expected = pinball_loss(
            preds, batch["target"], target_mask=batch["target_mask"], sample_weights=weights
        ) + 0.1 * index_coupling_penalty(
            preds, batch["last_obs"], batch["target_mask"], sample_weights=weights
        )
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(preds.grad).all())


class TestMonotonicQuantileHead(unittest.TestCase):
    """Forma dell'output, assenza di quantile crossing e previsione residua."""

    def test_output_contract_and_no_crossing_on_extreme_inputs(self) -> None:
        torch.manual_seed(0)
        head = MonotonicQuantileHead(in_features=16, residual=True)
        # Pesi e input casuali e molto grandi per mettere alla prova la monotonicità.
        with torch.no_grad():
            for p in head.parameters():
                p.normal_(0.0, 5.0)
        x = torch.randn(8, 3, 16) * 50.0
        last_obs = torch.randn(8, 3)

        preds = head(x, last_obs)
        validate_predictions(preds, batch_size=8, require_monotonic_quantiles=True)
        self.assertEqual(tuple(preds.shape), (8, 3, 3, 3))

    def test_initial_residual_head_equals_persistence(self) -> None:
        head = MonotonicQuantileHead(in_features=16, residual=True, init_spread=0.5)
        x = torch.randn(4, 3, 16)
        last_obs = torch.randn(4, 3)
        preds = head(x, last_obs)

        # Pesi a zero all'inizio: mediana = last_obs per ogni step, intervalli +-0.5.
        expected_median = last_obs.unsqueeze(1).expand(-1, 3, -1)
        torch.testing.assert_close(preds[..., 1], expected_median)
        torch.testing.assert_close(preds[..., 1] - preds[..., 0], torch.full((4, 3, 3), 0.5))
        torch.testing.assert_close(preds[..., 2] - preds[..., 1], torch.full((4, 3, 3), 0.5))

    def test_direct_head_ignores_last_obs(self) -> None:
        head = MonotonicQuantileHead(in_features=16, residual=False)
        x = torch.randn(4, 3, 16)
        preds = head(x)  # last_obs non necessaria
        validate_predictions(preds, batch_size=4, require_monotonic_quantiles=True)
        torch.testing.assert_close(preds[..., 1], torch.zeros(4, 3, 3))

    def test_residual_head_requires_last_obs(self) -> None:
        head = MonotonicQuantileHead(in_features=16, residual=True)
        with self.assertRaises(ValueError):
            head(torch.randn(4, 3, 16))

    def test_gradients_reach_the_head(self) -> None:
        head = MonotonicQuantileHead(in_features=16)
        x = torch.randn(4, 3, 16)
        loss = pinball_loss(head(x, torch.randn(4, 3)), torch.randn(4, 3, 3))
        loss.backward()
        # Anche con i pesi inizializzati a zero il gradiente sui pesi è non nullo.
        self.assertTrue(head.proj.weight.grad.abs().sum() > 0)

    def test_per_target_nonlinear_heads(self) -> None:
        # 3 piccole teste dedicate (NDVI, GNDVI, EVI): partenza uguale alla persistenza,
        # quantili monotoni e gradienti attivi su ciascuna delle 3 teste.
        head = MonotonicQuantileHead(in_features=16, residual=True, init_spread=0.5, head_hidden_dim=12)
        x = torch.randn(4, 3, 16)
        last_obs = torch.randn(4, 3)

        preds = head(x, last_obs)
        validate_predictions(preds, batch_size=4, require_monotonic_quantiles=True)
        torch.testing.assert_close(preds[..., 1], last_obs.unsqueeze(1).expand(-1, 3, -1))

        loss = pinball_loss(preds, torch.randn(4, 3, 3))
        loss.backward()
        for sub_head in head.target_heads:
            self.assertTrue(sub_head[-1].weight.grad.abs().sum() > 0)

        with self.assertRaises(ValueError):
            MonotonicQuantileHead(in_features=16, head_hidden_dim=0)

    def test_last_obs_skip_connection_conditions_interval_widths(self) -> None:
        # Con condition_on_last_obs=True (default quando residual=True), cambiare
        # last_obs deve poter modificare anche le ampiezze asimmetriche (q50-q10, q90-q50).
        torch.manual_seed(0)
        head = MonotonicQuantileHead(in_features=16, residual=True, head_hidden_dim=12)
        for sub_head in head.target_heads:
            torch.nn.init.normal_(sub_head[-1].weight, std=0.2)

        x = torch.randn(4, 3, 16)
        p_low = head(x, torch.full((4, 3), -1.0))
        p_high = head(x, torch.full((4, 3), 1.5))

        spread_low_1 = p_low[..., 1] - p_low[..., 0]
        spread_low_2 = p_high[..., 1] - p_high[..., 0]
        self.assertFalse(torch.allclose(spread_low_1, spread_low_2))

    def test_non_residual_with_condition_on_last_obs(self) -> None:
        torch.manual_seed(0)
        head = MonotonicQuantileHead(
            in_features=16, residual=False, condition_on_last_obs=True, head_hidden_dim=12
        )
        x = torch.randn(4, 3, 16)
        # A pesi finali nulli (init), q0.5 = 0 anche se last_obs != 0.
        preds_init = head(x, torch.full((4, 3), 0.7))
        torch.testing.assert_close(preds_init[..., 1], torch.zeros(4, 3, 3))

        for sub_head in head.target_heads:
            torch.nn.init.normal_(sub_head[-1].weight, std=0.2)
        p_low = head(x, torch.full((4, 3), -1.0))
        p_high = head(x, torch.full((4, 3), 1.5))
        validate_predictions(p_low, batch_size=4, require_monotonic_quantiles=True)
        validate_predictions(p_high, batch_size=4, require_monotonic_quantiles=True)
        self.assertFalse(torch.allclose(p_low[..., 1], p_high[..., 1]))
        self.assertFalse(torch.allclose(p_low[..., 1] - p_low[..., 0], p_high[..., 1] - p_high[..., 0]))


class TestStepFeaturesAndTimeEncoding(unittest.TestCase):
    """Input mask-aware e codifica temporale su feature variabili e sequenze lunghe."""

    def test_step_features_default_and_ablated(self) -> None:
        # F = 21 (default) e F = 20 (ablation con una feature rimossa).
        for num_features in (N_DEFAULT_FEATURES, N_DEFAULT_FEATURES - 1):
            batch = make_dummy_batch(batch_size=4, num_features=num_features)
            feats = build_step_features(
                batch["history"], batch["history_mask"], batch["history_delta_t"], batch["history_padding_mask"]
            )
            B, T, F = batch["history"].shape
            self.assertEqual(tuple(feats.shape), (B, T, step_feature_dim(num_features)))
            self.assertTrue(torch.isfinite(feats).all())

            # I flag di presenza (seconda metà) sono 1 esattamente dove il valore è osservato.
            presence = feats[..., F : 2 * F]
            torch.testing.assert_close(presence, (~batch["history_mask"]).float())

            # Sul padding tutti i canali (valori, presenza, tempo) sono 0.
            pad = batch["history_padding_mask"]
            if pad.any():
                self.assertTrue(torch.all(feats[pad] == 0))

    def test_step_features_rezero_values_under_mask(self) -> None:
        values = torch.ones(1, 2, 2)
        mask = torch.tensor([[[True, False], [False, False]]])
        delta_t = torch.tensor([[-1.0, 0.0]])
        feats = build_step_features(values, mask, delta_t)
        self.assertEqual(feats[0, 0, 0].item(), 0.0)  # valore mascherato riportato a 0
        self.assertEqual(feats[0, 0, 2].item(), 0.0)  # flag di presenza = 0
        self.assertEqual(feats[0, 0, 3].item(), 1.0)  # flag di presenza = 1

    def test_long_sequences_160_days(self) -> None:
        batch = make_dummy_batch(
            batch_size=3, min_hist_len=150, max_hist_len=160, min_fut_len=150, max_fut_len=160
        )
        encoder = ContinuousTimeEncoding(d_model=16)
        h_enc = encoder(batch["history_delta_t"], batch["history_padding_mask"])
        f_enc = encoder(batch["future_delta_t"], batch["future_padding_mask"])
        self.assertEqual(h_enc.shape[-1], 16)
        self.assertTrue(torch.isfinite(h_enc).all() and torch.isfinite(f_enc).all())

        feats = build_step_features(
            batch["future"], batch["future_mask"], batch["future_delta_t"], batch["future_padding_mask"]
        )
        self.assertTrue(torch.isfinite(feats).all())

    def test_time_encoding_distinguishes_days_and_masks_padding(self) -> None:
        encoder = ContinuousTimeEncoding(d_model=16)
        days = torch.arange(-160, 161, dtype=torch.float32)  # da -160 a +160 giorni
        enc = encoder(days)
        self.assertEqual(tuple(enc.shape), (days.numel(), 16))

        # Giorni diversi -> codifiche diverse (distanza minima tra tutte le coppie > 0).
        distances = torch.cdist(enc, enc) + torch.eye(days.numel()) * 1e6
        self.assertGreater(distances.min().item(), 1e-3)

        # Le posizioni di padding vengono azzerate.
        dt = torch.tensor([[1.0, 2.0, 0.0]])
        pad = torch.tensor([[False, False, True]])
        self.assertTrue(torch.all(encoder(dt, pad)[0, 2] == 0))

        # La codifica non ha parametri addestrabili.
        self.assertEqual(sum(p.numel() for p in encoder.parameters()), 0)

    def test_time_encoding_rejects_odd_dimension(self) -> None:
        with self.assertRaises(ValueError):
            ContinuousTimeEncoding(d_model=15)


class TestCouplingPenalty(unittest.TestCase):
    """Penalità opzionale di coerenza |ΔNDVI - ΔGNDVI| (spenta di default a 0.0)."""

    def test_hand_computation_and_masking(self) -> None:
        # last_obs: NDVI=0.5, GNDVI=0.4, EVI=0.3
        last_obs = torch.tensor([[0.5, 0.4, 0.3]])
        # Mediane previste (q=0.5, indice 1 sull'ultimo asse):
        #   step 0: NDVI=0.7 (Δ=+0.2), GNDVI=0.5 (Δ=+0.1) -> |0.2 - 0.1| = 0.1
        #   step 1: NDVI=0.5 (Δ= 0.0), GNDVI=0.1 (Δ=-0.3) -> |0.0 - (-0.3)| = 0.3
        #   step 2: NDVI=0.6 (Δ=+0.1), GNDVI=0.5 (Δ=+0.1) -> |0.1 - 0.1| = 0.0
        preds = torch.zeros(1, 3, 3, 3)
        preds[0, :, 0, 1] = torch.tensor([0.7, 0.5, 0.6])
        preds[0, :, 1, 1] = torch.tensor([0.5, 0.1, 0.5])

        # Media sui 3 step: (0.1 + 0.3 + 0.0) / 3
        torch.testing.assert_close(index_coupling_penalty(preds, last_obs), torch.tensor(0.4 / 3.0))

        # Mascherando GNDVI allo step 1 restano validi step 0 (0.1) e step 2 (0.0) -> media 0.05.
        mask = torch.zeros(1, 3, 3, dtype=torch.bool)
        mask[0, 1, 1] = True
        torch.testing.assert_close(index_coupling_penalty(preds, last_obs, mask), torch.tensor(0.05))

    def test_pinball_with_coupling_off_and_on(self) -> None:
        batch = make_dummy_batch(batch_size=4)
        preds = torch.randn(4, 3, 3, 3, requires_grad=True)

        # Default config: coupling_weight == 0.0 (spenta, non richiede last_obs).
        cfg = load_config()
        self.assertEqual(cfg["training"]["coupling_weight"], 0.0)
        pure = build_loss(cfg)
        pure_loss = pure(preds, batch["target"], batch["target_mask"])
        torch.testing.assert_close(pure_loss, pinball_loss(preds, batch["target"], target_mask=batch["target_mask"]))

        # Coupling acceso (0.1): loss = pure + 0.1 * penalty, gradienti finiti.
        coupled = PinballLoss(coupling_weight=0.1)
        expected = pure_loss + 0.1 * index_coupling_penalty(preds, batch["last_obs"], batch["target_mask"])
        loss = coupled(preds, batch["target"], batch["target_mask"], last_obs=batch["last_obs"])
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(preds.grad).all())

        # Coupling > 0 senza last_obs -> errore esplicito.
        with self.assertRaises(ValueError):
            coupled(preds.detach(), batch["target"], batch["target_mask"])


class TestClearSkyTrends(unittest.TestCase):
    """Estrazione vettorizzata di ΔI e velocità ΔI/Δt dai 3 passaggi clear-sky."""

    def test_hand_computation_and_padding_invariance(self) -> None:
        # 1 campione, 16 giorni validi (0..15) + 4 di padding (16..19), 3 colonne target.
        # Passaggi clear-sky ai giorni 0, 10, 15 (dt_recent = 5, dt_total = 15):
        #   giorno  0: [0.2, 0.1, 0.0]
        #   giorno 10: [0.5, 0.4, 0.2]
        #   giorno 15: [0.6, 0.5, 0.3]
        history = torch.zeros(1, 20, 3)
        h_mask = torch.ones(1, 20, 3, dtype=torch.bool)
        h_pad = torch.zeros(1, 20, dtype=torch.bool)
        h_pad[0, 16:] = True
        history[0, 16:] = 99.0  # rumore sul padding: deve essere ignorato

        history[0, 0] = torch.tensor([0.2, 0.1, 0.0])
        history[0, 10] = torch.tensor([0.5, 0.4, 0.2])
        history[0, 15] = torch.tensor([0.6, 0.5, 0.3])
        h_mask[0, [0, 10, 15], :] = False

        batch = {"history": history, "history_mask": h_mask, "history_padding_mask": h_pad}
        trends = extract_clear_sky_trends(batch, delta_t_scale=30.0)
        self.assertEqual(tuple(trends.shape), (1, TREND_FEATURE_DIM))

        # d_recent = I_3 - I_2 = [0.1, 0.1, 0.1]
        torch.testing.assert_close(trends[0, 0:3], torch.tensor([0.1, 0.1, 0.1]))
        # rate_recent = 0.1 / 5 * 30 = 0.6
        torch.testing.assert_close(trends[0, 3:6], torch.tensor([0.6, 0.6, 0.6]))
        # d_total = I_3 - I_1 = [0.4, 0.4, 0.3]
        torch.testing.assert_close(trends[0, 6:9], torch.tensor([0.4, 0.4, 0.3]))
        # rate_total = [0.4, 0.4, 0.3] / 15 * 30 = [0.8, 0.8, 0.6]
        torch.testing.assert_close(trends[0, 9:12], torch.tensor([0.8, 0.8, 0.6]))
        # dt_recent_norm = 5/30, dt_total_norm = 15/30
        torch.testing.assert_close(trends[0, 12:15], torch.full((3,), 5.0 / 30.0))
        torch.testing.assert_close(trends[0, 15:18], torch.full((3,), 15.0 / 30.0))
        # has_recent = 1, has_total = 1
        torch.testing.assert_close(trends[0, 18:24], torch.ones(6))

    def test_single_observation_sets_unavailable_flags_without_nan(self) -> None:
        history = torch.zeros(2, 10, 3)
        h_mask = torch.ones(2, 10, 3, dtype=torch.bool)
        h_pad = torch.zeros(2, 10, dtype=torch.bool)
        # Campione 0: una sola osservazione; Campione 1: zero osservazioni.
        history[0, 9] = torch.tensor([0.5, 0.4, 0.3])
        h_mask[0, 9] = False

        trends = extract_clear_sky_trends({"history": history, "history_mask": h_mask, "history_padding_mask": h_pad})
        self.assertTrue(torch.isfinite(trends).all())
        self.assertTrue(torch.all(trends == 0.0))

    def test_explicit_target_col_indices_with_31_features(self) -> None:
        # Simula F = 31 (es. 21 feature base + 10 colonne extra appese in fondo):
        # le colonne 18..20 contengono i veri indici [NDVI, GNDVI, EVI], mentre
        # le ultime 3 colonne (28..30) contengono valori diversi (77.0) per verificare il selettore.
        history = torch.full((1, 16, 31), 77.0)
        h_mask = torch.ones((1, 16, 31), dtype=torch.bool)
        h_pad = torch.zeros((1, 16), dtype=torch.bool)

        history[0, 0, 18:21] = torch.tensor([0.2, 0.1, 0.0])
        history[0, 10, 18:21] = torch.tensor([0.5, 0.4, 0.2])
        history[0, 15, 18:21] = torch.tensor([0.6, 0.5, 0.3])
        h_mask[0, [0, 10, 15], 18:21] = False
        h_mask[0, :, 28:31] = False  # anche le ultime 3 colonne sono "osservate" ma sono slope!

        batch = {"history": history, "history_mask": h_mask, "history_padding_mask": h_pad}
        trends = extract_clear_sky_trends(batch, delta_t_scale=30.0, target_col_indices=(18, 19, 20))
        torch.testing.assert_close(trends[0, 0:3], torch.tensor([0.1, 0.1, 0.1]))
        torch.testing.assert_close(trends[0, 6:9], torch.tensor([0.4, 0.4, 0.3]))

    def test_zero_history_delta_t_zeroes_rates_and_dt_channels_only(self) -> None:
        history = torch.zeros(1, 16, 3)
        h_mask = torch.ones(1, 16, 3, dtype=torch.bool)
        h_pad = torch.zeros(1, 16, dtype=torch.bool)
        history[0, 0] = torch.tensor([0.2, 0.1, 0.0])
        history[0, 10] = torch.tensor([0.5, 0.4, 0.2])
        history[0, 15] = torch.tensor([0.6, 0.5, 0.3])
        h_mask[0, [0, 10, 15], :] = False

        # Con history_delta_t attivo (add_delta_t=True): identico al calcolo da indici.
        h_dt_on = torch.arange(-15, 1, dtype=torch.float32).unsqueeze(0)
        batch_on = {
            "history": history,
            "history_mask": h_mask,
            "history_padding_mask": h_pad,
            "history_delta_t": h_dt_on,
        }
        trends_on = extract_clear_sky_trends(batch_on, delta_t_scale=30.0)
        trends_legacy = extract_clear_sky_trends(
            {"history": history, "history_mask": h_mask, "history_padding_mask": h_pad},
            delta_t_scale=30.0,
        )
        torch.testing.assert_close(trends_on, trends_legacy, atol=0.0, rtol=0.0)

        # Con history_delta_t azzerato (add_delta_t=False): d_recent/d_total e flag invariati,
        # mentre rate_recent, rate_total, dt_recent_norm e dt_total_norm sono esattamente 0.0.
        batch_off = dict(batch_on, history_delta_t=torch.zeros(1, 16))
        trends_off = extract_clear_sky_trends(batch_off, delta_t_scale=30.0)
        torch.testing.assert_close(trends_off[0, 0:3], torch.tensor([0.1, 0.1, 0.1]))   # d_recent
        torch.testing.assert_close(trends_off[0, 3:6], torch.zeros(3))                 # rate_recent
        torch.testing.assert_close(trends_off[0, 6:9], torch.tensor([0.4, 0.4, 0.3]))   # d_total
        torch.testing.assert_close(trends_off[0, 9:12], torch.zeros(3))                # rate_total
        torch.testing.assert_close(trends_off[0, 12:15], torch.zeros(3))               # dt_recent_norm
        torch.testing.assert_close(trends_off[0, 15:18], torch.zeros(3))               # dt_total_norm
        torch.testing.assert_close(trends_off[0, 18:24], torch.ones(6))                # has_recent / has_total


if __name__ == "__main__":
    unittest.main()
