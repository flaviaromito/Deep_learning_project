"""Baseline lineare meteo-aware (`LinearWeatherBaseline`): Ridge Regression + quantili empirici OOF.

Affianca alle architetture non lineari (`ResidualMLPBaseline`, `EncoderDecoderGRU`,
`CrossAttentionForecaster`, `QuantileGBDTModel`) un riferimento lineare interpretabile
che risponde a una domanda metodologica fondamentale: quanto del guadagno rispetto alla
persistenza deriva semplicemente da una combinazione lineare delle covariate meteo
(passate e future) e dei trend clear-sky, e quanto dalle architetture non lineari?

Caratteristiche principali:
1. **Stesse feature causali e mask-aware di `ResidualMLPBaseline`**: riassunto di
   `history`, giorno `t0`, riassunto causale di `future` fino al target `h`,
   giorno del target, `last_obs`, `target_delta_t` e trend clear-sky (se attivi),
   senza alcuna interpolazione.
2. **Zero leakage da `val_loader` e da `future` successivo al target**:
   `fit_from_loaders` ignora intenzionalmente `val_loader`. Per ciascuno dei
   `3 x 3` target `(step, indice)`, seleziona la regolarizzazione `alpha` tramite
   cross-validation raggruppata per area (`GroupKFold`) sul solo `train_loader`,
   stima i quantili empirici `(0.1, 0.5, 0.9)` sui residui out-of-fold (OOF)
   e rifitta infine `Ridge` sull'intero `train_loader`. In questo modo `val`
   resta completamente pulito per confronto e calibrazione CQR post-hoc.
3. **Serializzazione 100% nativa in PyTorch (`weights_only=True`)**: pesi,
   statistiche di standardizzazione e offset quantili sono salvati in buffer
   registrati dentro `best.pt`.

Firma conforme al contratto (`docs/batch_contract.md`):
    preds = model(batch)    # (B, 3, 3, Q) = (batch, step, indice, quantile)
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from torch import nn

from src.contract import N_FUTURE, N_TARGETS, QUANTILES
from src.models.baselines import _summarize_future_windows, _summarize_history
from src.models.common import (
    DEFAULT_DELTA_T_SCALE,
    TREND_FEATURE_DIM,
    build_step_features,
    extract_clear_sky_trends,
    gather_time_steps,
    step_feature_dim,
    weighted_quantiles,
)


class LinearWeatherBaseline(nn.Module):
    """Modello lineare `Ridge` multi-step per residui rispetto a `last_obs` + quantili OOF.

    Args:
        num_features: numero di feature `F` del batch.
        quantiles: livelli quantilici da stimare (default `(0.1, 0.5, 0.9)`).
        alphas: griglia dei coefficienti di regolarizzazione L2 esplorati via CV per area.
        n_cv_folds: numero massimo di fold per `GroupKFold` sul solo train.
        use_trend_features: se True include i 24 trend clear-sky di `extract_clear_sky_trends`.
        target_col_indices: indici 0-based delle 3 colonne `[NDVI, GNDVI, EVI]` in `history`.
        residual: se True fitta sui residui `target - last_obs` e somma `last_obs` in inferenza.
        delta_t_scale: fattore di scala temporale (default 30 giorni).
    """

    def __init__(
        self,
        num_features: int,
        quantiles: Sequence[float] = QUANTILES,
        alphas: Sequence[float] = (1.0, 10.0, 100.0, 1000.0, 10000.0),
        n_cv_folds: int = 5,
        use_trend_features: bool = True,
        target_col_indices: Sequence[int] | None = None,
        residual: bool = True,
        delta_t_scale: float = DEFAULT_DELTA_T_SCALE,
    ) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError("num_features deve essere positivo.")
        q_tuple = tuple(float(q) for q in quantiles)
        if not q_tuple or any(not 0.0 < q < 1.0 for q in q_tuple):
            raise ValueError(f"I quantili devono essere in (0, 1), trovati {q_tuple}.")
        if any(b <= a for a, b in zip(q_tuple, q_tuple[1:])):
            raise ValueError(f"I quantili devono essere strettamente crescenti, trovati {q_tuple}.")
        alpha_tuple = tuple(float(a) for a in alphas)
        if not alpha_tuple or any(a <= 0.0 or not np.isfinite(a) for a in alpha_tuple):
            raise ValueError(f"alphas deve contenere valori finiti > 0, trovato {alphas}.")
        if int(n_cv_folds) < 2:
            raise ValueError(f"n_cv_folds deve essere >= 2, trovato {n_cv_folds}.")
        if delta_t_scale <= 0.0:
            raise ValueError("delta_t_scale deve essere positivo.")

        self.num_features = int(num_features)
        self.quantiles = q_tuple
        self.alphas = alpha_tuple
        self.n_cv_folds = int(n_cv_folds)
        self.use_trend_features = bool(use_trend_features)
        self.target_col_indices = tuple(int(i) for i in target_col_indices) if target_col_indices is not None else None
        self.residual = bool(residual)
        self.delta_t_scale = float(delta_t_scale)

        trend_dim = TREND_FEATURE_DIM if self.use_trend_features else 0
        self.feature_dim = 4 * step_feature_dim(self.num_features) + N_TARGETS + 1 + trend_dim

        n_q = len(self.quantiles)
        self.register_buffer("x_mean", torch.zeros((N_FUTURE, self.feature_dim), dtype=torch.float32))
        self.register_buffer("x_scale", torch.ones((N_FUTURE, self.feature_dim), dtype=torch.float32))
        self.register_buffer("weights", torch.zeros((N_FUTURE, N_TARGETS, self.feature_dim), dtype=torch.float32))
        self.register_buffer("biases", torch.zeros((N_FUTURE, N_TARGETS), dtype=torch.float32))
        self.register_buffer("residual_offsets", torch.zeros((N_FUTURE, N_TARGETS, n_q), dtype=torch.float32))
        self.register_buffer("selected_alphas", torch.zeros((N_FUTURE, N_TARGETS), dtype=torch.float32))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    def _extract_features(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """Estrae il tensore tabellare causale `(B, 3, D)` dal batch."""
        history = batch["history"]
        F = int(history.shape[-1])
        if F != self.num_features:
            raise ValueError(
                f"Il batch ha {F} feature ma il modello è stato creato con num_features={self.num_features}."
            )
        positions = batch["future_target_positions"]

        h_feats = build_step_features(
            history,
            batch["history_mask"],
            batch["history_delta_t"],
            batch["history_padding_mask"],
            self.delta_t_scale,
        )
        f_feats = build_step_features(
            batch["future"],
            batch["future_mask"],
            batch["future_delta_t"],
            batch["future_padding_mask"],
            self.delta_t_scale,
        )

        history_summary = _summarize_history(
            h_feats, F, batch["history_len"], self.delta_t_scale, target_delta_t=batch["target_delta_t"]
        )
        t0_index = (batch["history_len"] - 1).unsqueeze(1)
        t0_features = gather_time_steps(h_feats, t0_index).squeeze(1)
        past = torch.cat([history_summary, t0_features], dim=-1)
        past = past.unsqueeze(1).expand(-1, N_FUTURE, -1)

        future_windows = _summarize_future_windows(
            f_feats, F, positions, self.delta_t_scale, target_delta_t=batch["target_delta_t"]
        )
        target_days = gather_time_steps(f_feats, positions)
        last_obs_3 = batch["last_obs"].to(history.dtype).unsqueeze(1).expand(-1, N_FUTURE, -1)
        dt_3 = (batch["target_delta_t"].to(history.dtype) / self.delta_t_scale).unsqueeze(-1)

        parts = [past, future_windows, target_days, last_obs_3, dt_3]
        if self.use_trend_features:
            trends = extract_clear_sky_trends(batch, self.delta_t_scale, self.target_col_indices)
            parts.append(trends.to(history.dtype).unsqueeze(1).expand(-1, N_FUTURE, -1))

        return torch.cat(parts, dim=-1)

    @staticmethod
    def _standardize_pair(x_tr: np.ndarray, x_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mean = x_tr.mean(axis=0)
        std = x_tr.std(axis=0)
        scale = np.where(std < 1e-6, 1.0, std)
        return (x_tr - mean) / scale, (x_ev - mean) / scale, mean, scale

    @staticmethod
    def _weighted_mae(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray | None) -> float:
        err = np.abs(y_true - y_pred)
        if weights is None:
            return float(np.mean(err))
        return float(np.average(err, weights=weights))

    def _collect_train_arrays(
        self,
        train_loader: Iterable[Mapping[str, Any]],
        *,
        group_weights: Mapping[str, float] | None,
        sample_weight_by: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        xs, ys, masks, areas, ws = [], [], [], [], []
        for batch in train_loader:
            x_b = self._extract_features(batch).detach().cpu().numpy().astype(np.float64)
            target = batch["target"].detach().cpu().numpy().astype(np.float64)
            last_obs = batch["last_obs"].detach().cpu().numpy().astype(np.float64)
            y_fit = target - last_obs[:, None, :] if self.residual else target
            xs.append(x_b)
            ys.append(y_fit)
            masks.append(batch["target_mask"].detach().cpu().numpy().astype(bool))
            b_size = x_b.shape[0]
            if "area" in batch:
                areas.extend(str(a) for a in batch["area"])
            else:
                areas.extend(f"sample_{i}" for i in range(b_size))
            if group_weights is not None:
                ws.append(np.array([group_weights[str(g)] for g in batch[sample_weight_by]], dtype=np.float64))

        if not xs:
            raise ValueError("Impossibile addestrare LinearWeatherBaseline su un train_loader vuoto.")

        x_all = np.nan_to_num(np.concatenate(xs, axis=0), nan=0.0, posinf=0.0, neginf=0.0)
        return (
            x_all,
            np.concatenate(ys, axis=0),
            np.concatenate(masks, axis=0),
            np.asarray(areas, dtype=str),
            np.concatenate(ws, axis=0) if ws else None,
        )

    @torch.no_grad()
    def fit_from_loaders(
        self,
        train_loader: Iterable[Mapping[str, Any]],
        val_loader: Iterable[Mapping[str, Any]] | None = None,
        *,
        group_weights: Mapping[str, float] | None = None,
        sample_weight_by: str = "none",
        seed: int = 42,
        verbose: bool = True,
    ) -> "LinearWeatherBaseline":
        """Stima i `3 x 3` regressori Ridge e i quantili empirici OOF sul solo `train_loader`.

        `val_loader` viene intenzionalmente ignorato per garantire zero leakage:
        la scelta di `alpha` e gli offset dei quantili usano solo CV interna al train.
        """
        _ = val_loader  # esplicitamente non utilizzato
        x_all, y_all, mask_all, areas_all, w_all = self._collect_train_arrays(
            train_loader, group_weights=group_weights, sample_weight_by=sample_weight_by
        )

        x_mean_buf = np.zeros((N_FUTURE, self.feature_dim), dtype=np.float32)
        x_scale_buf = np.ones((N_FUTURE, self.feature_dim), dtype=np.float32)
        weights_buf = np.zeros((N_FUTURE, N_TARGETS, self.feature_dim), dtype=np.float32)
        biases_buf = np.zeros((N_FUTURE, N_TARGETS), dtype=np.float32)
        offsets_buf = np.zeros((N_FUTURE, N_TARGETS, len(self.quantiles)), dtype=np.float32)
        alphas_buf = np.zeros((N_FUTURE, N_TARGETS), dtype=np.float32)

        for h in range(N_FUTURE):
            x_h = x_all[:, h, :]
            mean_h = x_h.mean(axis=0)
            std_h = x_h.std(axis=0)
            scale_h = np.where(std_h < 1e-6, 1.0, std_h)
            x_mean_buf[h] = mean_h.astype(np.float32)
            x_scale_buf[h] = scale_h.astype(np.float32)
            x_h_norm = (x_h - mean_h) / scale_h

            for c in range(N_TARGETS):
                valid = (~mask_all[:, h, c]) & np.isfinite(y_all[:, h, c])
                n_valid = int(np.sum(valid))
                if n_valid == 0:
                    continue

                x_v = x_h[valid]
                x_v_norm = x_h_norm[valid]
                y_v = y_all[valid, h, c]
                a_v = areas_all[valid]
                w_v = w_all[valid] if w_all is not None else None

                if n_valid >= 4:
                    unique_areas = np.unique(a_v)
                    if unique_areas.size >= 2:
                        n_splits = min(self.n_cv_folds, int(unique_areas.size))
                        splits = list(GroupKFold(n_splits=n_splits).split(x_v, y_v, groups=a_v))
                    else:
                        n_splits = min(self.n_cv_folds, n_valid)
                        splits = list(KFold(n_splits=n_splits, shuffle=True, random_state=int(seed)).split(x_v))

                    best_alpha = self.alphas[0]
                    best_mae = float("inf")
                    best_oof = np.zeros_like(y_v)
                    for alpha in self.alphas:
                        oof_pred = np.empty_like(y_v)
                        for tr_idx, va_idx in splits:
                            x_tr_f, x_va_f, _, _ = self._standardize_pair(x_v[tr_idx], x_v[va_idx])
                            reg_f = Ridge(alpha=float(alpha), fit_intercept=True)
                            sw_tr = None if w_v is None else w_v[tr_idx]
                            reg_f.fit(x_tr_f, y_v[tr_idx], sample_weight=sw_tr)
                            oof_pred[va_idx] = reg_f.predict(x_va_f)
                        mae_oof = self._weighted_mae(y_v, oof_pred, w_v)
                        if mae_oof < best_mae:
                            best_mae = mae_oof
                            best_alpha = float(alpha)
                            best_oof = oof_pred
                    res_oof = y_v - best_oof
                else:
                    best_alpha = float(self.alphas[0])
                    reg_small = Ridge(alpha=best_alpha, fit_intercept=True)
                    reg_small.fit(x_v_norm, y_v, sample_weight=w_v)
                    res_oof = y_v - reg_small.predict(x_v_norm)

                q_off = np.sort(weighted_quantiles(res_oof, self.quantiles, weights=w_v)).astype(np.float32)

                reg_full = Ridge(alpha=float(best_alpha), fit_intercept=True)
                reg_full.fit(x_v_norm, y_v, sample_weight=w_v)

                weights_buf[h, c] = reg_full.coef_.astype(np.float32)
                biases_buf[h, c] = np.float32(reg_full.intercept_)
                offsets_buf[h, c] = q_off
                alphas_buf[h, c] = np.float32(best_alpha)

        device = self.x_mean.device
        self.x_mean.copy_(torch.from_numpy(x_mean_buf).to(device=device, dtype=self.x_mean.dtype))
        self.x_scale.copy_(torch.from_numpy(x_scale_buf).to(device=device, dtype=self.x_scale.dtype))
        self.weights.copy_(torch.from_numpy(weights_buf).to(device=device, dtype=self.weights.dtype))
        self.biases.copy_(torch.from_numpy(biases_buf).to(device=device, dtype=self.biases.dtype))
        self.residual_offsets.copy_(torch.from_numpy(offsets_buf).to(device=device, dtype=self.residual_offsets.dtype))
        self.selected_alphas.copy_(torch.from_numpy(alphas_buf).to(device=device, dtype=self.selected_alphas.dtype))
        self.fitted.fill_(True)

        if verbose:
            alphas_str = ", ".join(f"{float(a):g}" for a in alphas_buf.ravel())
            print(
                f"LinearWeatherBaseline fitted su {len(x_all)} finestre "
                f"(D={self.feature_dim}, alphas=[{alphas_str}])."
            )
        return self

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        x = self._extract_features(batch)  # (B, 3, D)
        dtype = x.dtype
        mean = self.x_mean.to(device=x.device, dtype=dtype).unsqueeze(0)
        scale = self.x_scale.to(device=x.device, dtype=dtype).unsqueeze(0)
        weights = self.weights.to(device=x.device, dtype=dtype)
        biases = self.biases.to(device=x.device, dtype=dtype).unsqueeze(0)
        offsets = self.residual_offsets.to(device=x.device, dtype=dtype).unsqueeze(0)

        x_norm = (x - mean) / scale
        point = torch.einsum("bhd,hcd->bhc", x_norm, weights) + biases
        if self.residual:
            point = point + batch["last_obs"].to(device=x.device, dtype=dtype).unsqueeze(1)
        return point.unsqueeze(-1) + offsets
