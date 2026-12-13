"""Baseline del progetto: persistenza e MLP residuo.

Una baseline è un modello semplice che fa da metro di paragone: un modello più
complesso è utile solo se la batte chiaramente. Qui ce ne sono due:

1. `PersistenceModel` (zero parametri): prevede che gli indici restino uguali
   all'ultima osservazione clear-sky. È il riferimento minimo da battere.

2. `ResidualMLPBaseline`: rete neurale compatta con riassunto causale.
   Non legge i giorni uno per uno: riassume `history` e la finestra causale di
   `future` fino a ciascun target (medie/integrali impliciti dei driver
   agrometeo) insieme al giorno t0, al giorno del target, ai trend clear-sky
   e alla codifica continua `delta_t`. Questo inductive bias perde l'ordine
   fine giorno-per-giorno, ma agisce come filtro passa-basso contro il rumore
   additivo del meteo futuro e non degrada al raddoppiare della lunghezza
   della sequenza su `ood_s`; per questo è molto competitivo (e spesso
   superiore ai singoli modelli sequenziali) sugli split OOD, oltre a
   fornire un bias complementare nell'ensemble multi-architettura.

Entrambi rispettano il contratto dei modelli (docs/batch_contract.md):
    preds = model(batch)    # (B, 3, 3, 3) = (batch, step, indice, quantile)
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from src.contract import N_FUTURE, N_QUANTILES, N_TARGETS, QUANTILES
from src.models.common import (
    DEFAULT_DELTA_T_SCALE,
    TREND_FEATURE_DIM,
    ContinuousTimeEncoding,
    MonotonicQuantileHead,
    build_step_features,
    extract_clear_sky_trends,
    gather_time_steps,
    step_feature_dim,
    weighted_quantiles,
)


# =============================================================================
# 1. Persistenza
# =============================================================================


class PersistenceModel(nn.Module):
    """Prevede per tutti e 3 gli step l'ultima osservazione clear-sky (`last_obs`).

    I tre quantili coincidono (intervallo di ampiezza zero): la persistenza non
    ha una stima dell'incertezza. Serve come riferimento per le metriche
    puntuali (RMSE, MAE, WMAPE, MASE) e per la Pinball Loss.

    È comunque un nn.Module con la stessa firma degli altri modelli, così
    training ed eval lo trattano come qualsiasi rete. Non ha parametri: il
    training loop deve saltare l'ottimizzazione per questo modello.
    """

    def __init__(self, num_features: int | None = None) -> None:
        super().__init__()
        # num_features è accettato solo per avere la stessa firma di tutti i
        # modelli (build_model lo passa sempre); qui non serve.
        self.num_features = num_features

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        last_obs = batch["last_obs"]  # (B, C), stessa scala di batch["target"]
        B, C = last_obs.shape
        # (B, C) -> (B, 1, C, 1) -> (B, 3, C, 3): stesso valore per ogni step e quantile.
        return last_obs[:, None, :, None].expand(B, N_FUTURE, C, N_QUANTILES).contiguous()


class ProbabilisticPersistenceModel(nn.Module):
    """Persistenza probabilistica: `last_obs` + offset empirici costanti dei quantili.

    Stima sul solo split di train i quantili empirici (eventualmente pesati per
    `group_weights`, coerenti con la Pinball Loss pesata) dei residui della persistenza:

        offsets[h, c, q] = Quantile_q(target_train[:, h, c] - last_obs_train[:, c])

    e in inferenza prevede:

        preds[b, h, c, q] = last_obs[b, c] + offsets[h, c, q]

    Rispetta il contratto dei modelli (`(B, 3, 3, Q)`, quantili monotoni non
    incrociati) e salva gli offset come buffer PyTorch dentro `best.pt`, così
    `train.py` ed `eval.py` lo gestiscono come qualsiasi altro modello senza
    ottimizzazione a gradiente (0 parametri addestrabili).
    """

    def __init__(
        self,
        num_features: int | None = None,
        quantiles: Sequence[float] = QUANTILES,
        center_on_last_obs: bool = False,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.quantiles = tuple(float(q) for q in quantiles)
        if not self.quantiles or any(not 0.0 < q < 1.0 for q in self.quantiles):
            raise ValueError(f"I quantili devono essere in (0, 1), trovati {self.quantiles}.")
        if any(b <= a for a, b in zip(self.quantiles, self.quantiles[1:])):
            raise ValueError(f"I quantili devono essere strettamente crescenti, trovati {self.quantiles}.")
        self.center_on_last_obs = bool(center_on_last_obs)

        self.register_buffer(
            "offsets",
            torch.zeros((N_FUTURE, N_TARGETS, len(self.quantiles)), dtype=torch.float32),
        )
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit_from_loader(
        self,
        loader: Iterable[Mapping[str, Any]],
        *,
        group_weights: Mapping[str, float] | None = None,
        sample_weight_by: str = "none",
    ) -> "ProbabilisticPersistenceModel":
        """Stima gli offset empirici `(3, 3, Q)` dei residui (eventualmente pesati) sul solo `train_loader`."""
        residual_chunks: list[np.ndarray] = []
        weight_chunks: list[np.ndarray] = []
        for batch in loader:
            target = batch["target"].detach().cpu().numpy().astype(np.float64)         # (B, H, C)
            last_obs = batch["last_obs"].detach().cpu().numpy().astype(np.float64)     # (B, C)
            target_mask = batch["target_mask"].detach().cpu().numpy().astype(bool)     # (B, H, C), True = mancante

            res = target - last_obs[:, None, :]
            invalid = target_mask | ~np.isfinite(res)
            res = np.where(invalid, np.nan, res)
            residual_chunks.append(res)
            if group_weights is not None:
                weight_chunks.append(
                    np.array([group_weights[str(g)] for g in batch[sample_weight_by]], dtype=np.float64)
                )

        if not residual_chunks:
            raise ValueError("Impossibile stimare ProbabilisticPersistenceModel su un loader vuoto.")

        all_res = np.concatenate(residual_chunks, axis=0)  # (N, H, C)
        all_w = np.concatenate(weight_chunks, axis=0) if weight_chunks else None
        n_steps, n_targets = all_res.shape[1], all_res.shape[2]
        n_q = len(self.quantiles)

        q_res = np.zeros((n_steps, n_targets, n_q), dtype=np.float32)
        for h in range(n_steps):
            for c in range(n_targets):
                ok = np.isfinite(all_res[:, h, c])
                if np.any(ok):
                    vals = all_res[ok, h, c]
                    w_vals = all_w[ok] if all_w is not None else None
                    q_res[h, c] = weighted_quantiles(vals, self.quantiles, weights=w_vals).astype(np.float32)

        if self.center_on_last_obs:
            med_idx = min(range(n_q), key=lambda i: abs(self.quantiles[i] - 0.5))
            q_res[:, :, med_idx] = 0.0
            # Garantisce monotonicità q_low <= 0.0 <= q_high attorno a last_obs.
            for i in range(med_idx):
                q_res[:, :, i] = np.minimum(q_res[:, :, i], 0.0)
            for i in range(med_idx + 1, n_q):
                q_res[:, :, i] = np.maximum(q_res[:, :, i], 0.0)

        q_res = np.sort(q_res, axis=-1)
        self.offsets.copy_(torch.from_numpy(q_res).to(device=self.offsets.device, dtype=self.offsets.dtype))
        self.fitted.fill_(True)
        return self

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        last_obs = batch["last_obs"]  # (B, C), stessa scala di batch["target"]
        offsets = self.offsets.to(device=last_obs.device, dtype=last_obs.dtype)
        return last_obs[:, None, :, None] + offsets[None, :, :, :]


# =============================================================================
# 2. MLP residuo
# =============================================================================


def _summarize_history(
    h_feats: torch.Tensor,
    num_features: int,
    history_len: torch.Tensor,
    delta_t_scale: float,
    target_delta_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Riassume tutta la history in un vettore di dimensione fissa, (B, 2F + 1).

    Contiene, per ogni feature:
    - la media sui soli giorni in cui è osservata (i mancanti non contano);
    - la frazione di giorni in cui è osservata;
    più la lunghezza della history (in giorni, scalata) — azzerata quando
    `add_delta_t=False` (`target_delta_t` tutto a zero) per non introdurre
    leakage temporale nell'ablation senza Δt.

    h_feats è l'output di build_step_features: i primi F canali sono i valori
    (0 dove mancanti o padding), i successivi F i flag di presenza.
    """
    F = num_features
    values = h_feats[..., :F]           # (B, T_h, F)
    presence = h_feats[..., F : 2 * F]  # (B, T_h, F)

    n_observed = presence.sum(dim=1)                      # (B, F) giorni osservati
    mean_values = values.sum(dim=1) / n_observed.clamp(min=1.0)  # clamp: evita 0/0
    length = history_len.to(h_feats.dtype).unsqueeze(-1)  # (B, 1)
    observed_fraction = n_observed / length
    scaled_len = length / delta_t_scale
    if target_delta_t is not None:
        has_dt = (target_delta_t != 0).any(dim=-1, keepdim=True)
        scaled_len = torch.where(has_dt, scaled_len, torch.zeros_like(scaled_len))

    return torch.cat([mean_values, observed_fraction, scaled_len], dim=-1)


def _summarize_future_windows(
    f_feats: torch.Tensor,
    num_features: int,
    target_positions: torch.Tensor,
    delta_t_scale: float,
    target_delta_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Riassunto causale del futuro: per ogni step, solo i giorni da t0+1 al suo target.

    Per lo step h con target al giorno pos[h] (0-based in future) usa i giorni
    0..pos[h] inclusi: lo step 1 non vede mai il meteo successivo al suo target.

    Per calcolare in un colpo solo le medie su finestre di lunghezza diversa
    usiamo le somme cumulative: la somma dei giorni 0..pos[h] è il valore della
    somma cumulativa in posizione pos[h].

    Returns:
        (B, 3, 2F + 1): media delle feature osservate nella finestra, frazione di
        giorni osservati, orizzonte della finestra scalato (`target_delta_t / scale`,
        quindi 0.0 quando `add_delta_t=False`).
    """
    F = num_features
    values = f_feats[..., :F]           # (B, T_f, F)
    presence = f_feats[..., F : 2 * F]  # (B, T_f, F)

    # Somme cumulative lungo il tempo, poi lettura nei giorni dei 3 target.
    window_sum = gather_time_steps(values.cumsum(dim=1), target_positions)          # (B, 3, F)
    window_observed = gather_time_steps(presence.cumsum(dim=1), target_positions)   # (B, 3, F)
    window_len = (target_positions + 1).to(f_feats.dtype).unsqueeze(-1)            # (B, 3, 1)

    mean_values = window_sum / window_observed.clamp(min=1.0)
    observed_fraction = window_observed / window_len
    scaled_horizon = (
        target_delta_t.to(f_feats.dtype).unsqueeze(-1) / delta_t_scale
        if target_delta_t is not None
        else window_len / delta_t_scale
    )

    return torch.cat([mean_values, observed_fraction, scaled_horizon], dim=-1)


class ResidualMLPBaseline(nn.Module):
    """Baseline neurale: riassunto causale delle sequenze + MLP + testa dei quantili.

    Per ciascuno dei 3 step futuri costruisce un vettore con 5 blocchi:
      1. riassunto della history (medie delle feature osservate, frazioni osservate);
      2. il giorno t0 (ultimo giorno di history: stato attuale di vegetazione e meteo);
      3. riassunto causale del futuro, solo dai giorni t0+1 fino al target dello step;
      4. il giorno esatto del target (meteo previsto e calendario di quel giorno);
      5. la codifica continua dell'orizzonte (target_delta_t, in giorni).
    I blocchi 1-4 sono costruiti da build_step_features, quindi includono i flag
    di presenza: la rete distingue i dati mancanti dai valori nella media.

    Il vettore passa in un MLP (Linear -> LayerNorm -> GELU -> Dropout, ripetuto
    `num_layers` volte), con gli stessi pesi per tutti e 3 gli step, e infine
    nella MonotonicQuantileHead (quantili ordinati, previsione residua su last_obs).

    Scelte motivate:
    - LayerNorm invece di BatchNorm: normalizza ogni campione da solo, senza
      statistiche accumulate sul train, quindi è più robusta agli shift di ood-s e ood-t;
    - GELU: attivazione liscia, gradienti più regolari di ReLU;
    - Dropout: riduce l'overfitting sul train.

    Trade-off dell'inductive bias: le medie causali perdono l'ordine fine dei
    singoli giorni (es. pioggia al giorno +1 o al giorno +10 pesano uguale
    nella finestra), ma approssimano gli integrali cumulati dei driver
    fisiologici (GDD, VPD, radiazione, pioggia) attenuando il rumore additivo
    del meteo futuro e riducendo la varianza sulle sequenze lunghe OOD.
    """

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        time_dim: int = 16,
        use_trend_features: bool = True,
        target_col_indices: Sequence[int] | None = None,
        residual: bool = True,
        condition_on_last_obs: bool | None = None,
        init_spread: float = 0.5,
        delta_t_scale: float = DEFAULT_DELTA_T_SCALE,
    ) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError("num_features deve essere positivo.")
        if hidden_dim <= 0 or num_layers <= 0:
            raise ValueError("hidden_dim e num_layers devono essere positivi.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout deve essere in [0, 1).")

        self.num_features = num_features
        self.use_trend_features = bool(use_trend_features)
        self.target_col_indices = tuple(target_col_indices) if target_col_indices is not None else None
        self.delta_t_scale = delta_t_scale

        # Codifica sinusoidale dell'orizzonte di ciascun target (blocco 5).
        self.time_encoding = ContinuousTimeEncoding(time_dim)

        # Dimensione del vettore per step: 4 blocchi da (2F + 1) + codifica temporale (+ trend storici).
        trend_dim = TREND_FEATURE_DIM if self.use_trend_features else 0
        in_dim = 4 * step_feature_dim(num_features) + time_dim + trend_dim

        # MLP: num_layers blocchi Linear -> LayerNorm -> GELU -> Dropout.
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(num_layers):
            layers += [nn.Linear(d, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)]
            d = hidden_dim
        self.mlp = nn.Sequential(*layers)

        # Testa finale: 3 quantili ordinati per ciascuno dei 3 indici.
        self.head = MonotonicQuantileHead(
            hidden_dim,
            residual=residual,
            init_spread=init_spread,
            condition_on_last_obs=condition_on_last_obs,
        )

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        history = batch["history"]
        F = history.shape[-1]
        if F != self.num_features:
            raise ValueError(
                f"Il batch ha {F} feature ma il modello è stato creato con num_features={self.num_features}."
            )
        positions = batch["future_target_positions"]  # (B, 3)

        # --- Input mask-aware per ogni giorno: [valori, flag di presenza, delta_t scalato].
        h_feats = build_step_features(
            history, batch["history_mask"], batch["history_delta_t"],
            batch["history_padding_mask"], self.delta_t_scale,
        )  # (B, T_h, 2F + 1)
        f_feats = build_step_features(
            batch["future"], batch["future_mask"], batch["future_delta_t"],
            batch["future_padding_mask"], self.delta_t_scale,
        )  # (B, T_f, 2F + 1)

        # --- Blocchi 1-2: uguali per i 3 step (dipendono solo dal passato).
        history_summary = _summarize_history(
            h_feats, F, batch["history_len"], self.delta_t_scale, target_delta_t=batch["target_delta_t"]
        )
        t0_index = (batch["history_len"] - 1).unsqueeze(1)                 # (B, 1)
        t0_features = gather_time_steps(h_feats, t0_index).squeeze(1)      # (B, 2F + 1)
        past = torch.cat([history_summary, t0_features], dim=-1)          # (B, 2(2F + 1))
        past = past.unsqueeze(1).expand(-1, N_FUTURE, -1)                  # (B, 3, 2(2F + 1))

        # --- Blocchi 3-5: specifici di ciascuno step (+ eventuali trend storici ΔI, ΔI/Δt).
        future_windows = _summarize_future_windows(
            f_feats, F, positions, self.delta_t_scale, target_delta_t=batch["target_delta_t"]
        )  # (B, 3, 2F + 1)
        target_days = gather_time_steps(f_feats, positions)                                    # (B, 3, 2F + 1)
        horizon = self.time_encoding(batch["target_delta_t"])                                  # (B, 3, time_dim)

        parts = [past, future_windows, target_days, horizon]
        if self.use_trend_features:
            trends = extract_clear_sky_trends(batch, self.delta_t_scale, self.target_col_indices)  # (B, 24)
            parts.append(trends.unsqueeze(1).expand(-1, N_FUTURE, -1))    # (B, 3, 24)

        x = torch.cat(parts, dim=-1)  # (B, 3, in_dim)

        # --- MLP (stessi pesi per i 3 step) e testa dei quantili.
        return self.head(self.mlp(x), batch["last_obs"])  # (B, 3, 3, 3)
