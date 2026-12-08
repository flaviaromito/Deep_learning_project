"""Modello A (Ricorrente): Encoder–Decoder GRU per serie temporali irregolari.

Introduce un inductive bias ricorrente complementare a `ResidualMLPBaseline`:
invece di aggregare passato e futuro in statistiche riassuntive, legge le
sequenze **giorno per giorno**, rispettando:

1. **L'ordine temporale del meteo**: distingue una pioggia forte al giorno +1
   da una pioggia al giorno +14, integrando la dinamica meteorologica passo
   dopo passo.
2. **La causalità fisica sul futuro**:
   - L'**Encoder** legge `history` (tutta nota al momento t0) e può essere
     **bidirezionale (`BiGRU`)** senza alcun data leakage: confronta avanti e
     indietro i 3 passaggi clear-sky passati anche su storie lunghe 60–126 giorni.
   - Il **Decoder** è una **GRU strettamente unidirezionale (causale)** che
     parte dallo stato dell'Encoder e avanza su `future` giorno dopo giorno:
     allo step 1 (es. giorno +5) usa solo passato + meteo dei giorni +1..+5,
     mai il meteo dei giorni successivi.
3. **Nessuna interpolazione dei NaN e lunghezze arbitrarie**:
   - Ogni giorno entra tramite `build_step_features` (`[valori, ~mask, delta_t/30]`)
     sommato alla codifica sinusoidale continua `ContinuousTimeEncoding(delta_t)`,
     normalizzato per singolo campione (`LayerNorm`, più robusta su `ood-s`).
   - Sia Encoder sia Decoder usano `pack_padded_sequence` per ignorare al 100%
     i timestep di padding (funzionano su qualsiasi lunghezza, anche 160+ giorni).
4. **Output probabilistico ordinato e residuo**:
   - Gli stati del Decoder nei 3 giorni target (`future_target_positions`)
     vengono estratti con `gather_time_steps` e passati a `MonotonicQuantileHead`,
     garantendo `q0.1 <= q0.5 <= q0.9` e previsione residua su `last_obs`.

Compromesso OOD: lo stato nascosto ricorrente comprime la storia nel collo di
bottiglia `dec_h0` e introduce maggiore capacità/varianza rispetto all'MLP (da
cui `hidden_dim=64`, `dropout=0.25` in `config.yaml`), portando però errori
parzialmente decorrelati utili nell'ensemble multi-architettura.

Firma conforme al contratto (docs/batch_contract.md):
    preds = model(batch)    # (B, 3, 3, 3) = (batch, step, indice, quantile)
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.contract import N_FUTURE
from src.models.common import (
    DEFAULT_DELTA_T_SCALE,
    TREND_FEATURE_DIM,
    ContinuousTimeEncoding,
    MonotonicQuantileHead,
    build_step_features,
    extract_clear_sky_trends,
    gather_time_steps,
    step_feature_dim,
)


class _DayInputBlock(nn.Module):
    """Trasforma le feature grezze di ogni giorno (2F + 1) in un vettore `hidden_dim`.

    Applica:
      Linear(2F + 1 -> hidden_dim) + ContinuousTimeEncoding(delta_t)
      -> LayerNorm -> GELU -> Dropout

    Usare due blocchi separati per `history` e `future` permette alla rete di
    pesare in modo diverso i due segmenti (in `history` sono presenti i 3
    passaggi clear-sky degli indici; in `future` quelle 3 colonne sono sempre
    mascherate e contano meteo futuro + calendario).
    """

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, step_feats: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        # step_feats: (B, T, 2F + 1), time_emb: (B, T, hidden_dim)
        return self.drop(self.act(self.norm(self.proj(step_feats) + time_emb)))


class EncoderDecoderGRU(nn.Module):
    """Modello A: Encoder BiGRU su `history` + Decoder GRU causale su `future`.

    Args:
        num_features: numero di feature F nel batch (21 di default, meno se
            `drop_features` è attivo). Letto dinamicamente da `build_model`.
        hidden_dim: dimensione dello stato nascosto della GRU (deve essere pari
            per la codifica sinusoidale `ContinuousTimeEncoding`).
        num_layers: numero di strati ricorrenti sia nell'Encoder sia nel Decoder.
        dropout: dropout applicato in ingresso, tra gli strati GRU (se
            `num_layers > 1`) e prima della testa finale.
        bidirectional_encoder: se True (default), l'Encoder su `history` è una
            BiGRU (zero leakage: tutta `history` è nota a t0). Il Decoder su
            `future` resta SEMPRE unidirezionale per causalità fisica.
        residual: se True (default), prevede la variazione rispetto a `last_obs`.
        init_spread: semi-ampiezza iniziale dell'intervallo [q0.1, q0.9].
        delta_t_scale: divisore di `delta_t` dentro `build_step_features`.
    """

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 96,
        num_layers: int = 2,
        dropout: float = 0.15,
        bidirectional_encoder: bool = True,
        head_hidden_dim: int | None = 32,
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
        if hidden_dim <= 0 or hidden_dim % 2 != 0:
            raise ValueError(f"hidden_dim deve essere un intero pari e positivo, trovato {hidden_dim}.")
        if num_layers <= 0:
            raise ValueError("num_layers deve essere positivo.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout deve essere in [0, 1).")

        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional_encoder = bool(bidirectional_encoder)
        self.use_trend_features = bool(use_trend_features)
        self.target_col_indices = tuple(target_col_indices) if target_col_indices is not None else None
        self.delta_t_scale = delta_t_scale

        in_dim = step_feature_dim(num_features)  # 2F + 1 canali per giorno

        # Codifica temporale continua condivisa (zero parametri, valida oltre 150 giorni).
        self.time_encoding = ContinuousTimeEncoding(hidden_dim)

        # Proiezioni giornaliere separate per passato e futuro (con LayerNorm).
        self.history_in = _DayInputBlock(in_dim, hidden_dim, dropout)
        self.future_in = _DayInputBlock(in_dim, hidden_dim, dropout)

        # PyTorch applica il dropout interno della GRU solo quando num_layers > 1.
        gru_dropout = dropout if num_layers > 1 else 0.0

        # Encoder su `history`: opzionalmente bidirezionale (tutto il passato è noto a t0).
        self.encoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=self.bidirectional_encoder,
        )

        # Ponte Encoder -> Decoder: se l'Encoder è bidirezionale, per ogni layer
        # fondiamo lo stato finale forward e quello backward (2*H -> H).
        if self.bidirectional_encoder:
            self.bridge = nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.Tanh(),
            )
        else:
            self.bridge = None

        # Decoder su `future`: SEMPRE unidirezionale per rispettare la causalità fisica.
        self.decoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=False,
        )

        # Normalizzazione finale sui 3 passi target e testa multi-quantile monotona
        # (con 3 piccole teste non lineari dedicate per NDVI, GNDVI ed EVI).
        # Se `use_trend_features` è attivo, affianchiamo direttamente i trend fisici
        # estratti dai 3 passaggi clear-sky (ΔI e velocità ΔI/Δt) prima della testa.
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_drop = nn.Dropout(dropout)
        self.trend_norm = nn.LayerNorm(TREND_FEATURE_DIM) if self.use_trend_features else None
        head_in_dim = hidden_dim + (TREND_FEATURE_DIM if self.use_trend_features else 0)
        self.head = MonotonicQuantileHead(
            head_in_dim,
            residual=residual,
            init_spread=init_spread,
            head_hidden_dim=head_hidden_dim,
            condition_on_last_obs=condition_on_last_obs,
        )

    def _encode_history(
        self,
        h_emb: torch.Tensor,
        history_len: torch.Tensor,
    ) -> torch.Tensor:
        """Esegue l'Encoder sulla history ignorando il padding e restituisce lo stato (L, B, H)."""
        # pack_padded_sequence richiede le lunghezze su CPU: salta i passi di padding
        # evitando che valori finti o zeri alterino lo stato finale della GRU.
        packed = pack_padded_sequence(
            h_emb,
            lengths=history_len.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, h_n = self.encoder(packed)  # (num_layers * num_dirs, B, H)

        if self.bridge is None:
            return h_n  # (L, B, H)

        # Separa i due versi per ciascun layer: (L, 2, B, H) -> concatena -> (L, B, 2H).
        B = h_emb.shape[0]
        h_n = h_n.view(self.num_layers, 2, B, self.hidden_dim)
        h_cat = torch.cat([h_n[:, 0], h_n[:, 1]], dim=-1)  # (L, B, 2H)
        return self.bridge(h_cat).contiguous()             # (L, B, H)

    def _decode_future(
        self,
        f_emb: torch.Tensor,
        future_len: torch.Tensor,
        init_hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Esegue il Decoder causale sul futuro ignorando il padding -> (B, T_f, H)."""
        T_f = f_emb.shape[1]
        packed = pack_padded_sequence(
            f_emb,
            lengths=future_len.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.decoder(packed, init_hidden)
        dec_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=T_f)
        return dec_out  # (B, T_f, H)

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        history = batch["history"]
        F = history.shape[-1]
        if F != self.num_features:
            raise ValueError(
                f"Il batch ha {F} feature ma il modello è stato creato con num_features={self.num_features}."
            )

        # --- 1. Input mask-aware + codifica temporale continua per ogni giorno.
        h_step = build_step_features(
            history, batch["history_mask"], batch["history_delta_t"],
            batch["history_padding_mask"], self.delta_t_scale,
        )
        f_step = build_step_features(
            batch["future"], batch["future_mask"], batch["future_delta_t"],
            batch["future_padding_mask"], self.delta_t_scale,
        )
        h_time = self.time_encoding(batch["history_delta_t"], batch["history_padding_mask"])
        f_time = self.time_encoding(batch["future_delta_t"], batch["future_padding_mask"])

        h_emb = self.history_in(h_step, h_time)  # (B, T_h, H)
        f_emb = self.future_in(f_step, f_time)   # (B, T_f, H)

        # --- 2. Encoder su history -> stato iniziale del Decoder -> Decoder causale su future.
        dec_h0 = self._encode_history(h_emb, batch["history_len"])                  # (L, B, H)
        dec_out = self._decode_future(f_emb, batch["future_len"], dec_h0)           # (B, T_f, H)

        # --- 3. Lettura esattamente nei 3 giorni target (+ trend storici) e testa multi-quantile.
        target_repr = gather_time_steps(dec_out, batch["future_target_positions"])  # (B, 3, H)
        target_repr = self.out_drop(self.out_norm(target_repr))
        if self.trend_norm is not None:
            trends = self.trend_norm(
                extract_clear_sky_trends(batch, self.delta_t_scale, self.target_col_indices)
            )  # (B, 24)
            target_repr = torch.cat([target_repr, trends.unsqueeze(1).expand(-1, N_FUTURE, -1)], dim=-1)
        return self.head(target_repr, batch["last_obs"])                            # (B, 3, 3, 3)
