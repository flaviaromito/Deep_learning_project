"""Modello B (Attention / Transformer): CrossAttentionForecaster ispirato al TFT.

Introduce un inductive bias basato su Attention complementare a `ResidualMLPBaseline`
e `EncoderDecoderGRU`: a differenza della GRU, in cui tutta la storia passata
viene compressa in un unico stato nascosto, la **Cross-Attention** collega
direttamente ogni giorno futuro a tutti i giorni di `history` (in particolare
ai 3 passaggi clear-sky), indipendentemente da quanti giorni sono trascorsi.

Struttura in 4 passi:
1. **Ingresso con Gating leggero stile TFT (`_GatedInputBlock`)**:
   Ogni giorno entra tramite `build_step_features` (`[valori, ~mask, delta_t/30]`)
   sommato alla codifica sinusoidale continua `ContinuousTimeEncoding(delta_t)`
   (valida per qualsiasi lunghezza, anche 160+ giorni). Una porta (GLU con
   `sigmoid`) regola dinamicamente quanto peso dare alle feature di ciascun
   giorno, utile per attenuare il rumore crescente del meteo futuro.
2. **Encoder Transformer su `history`**:
   Self-Attention bidirezionale su tutta la storia passata (tutta nota a t0,
   quindi zero data leakage) con `src_key_padding_mask` nativa sui giorni di
   padding e `Pre-LayerNorm` (`norm_first=True`) per un training stabile.
3. **Decoder Transformer causale con Cross-Attention su `future`**:
   Ogni strato del Decoder esegue:
   - **Self-Attention causale** su `future` (maschera triangolare + padding
     mask): il giorno +5 vede solo i giorni +1..+5, mai il meteo successivo;
   - **Cross-Attention** da `future` verso la memoria dell'Encoder (`history`):
     ogni giorno futuro interroga direttamente i 3 passaggi clear-sky passati.
4. **Lettura sui 3 giorni target + Testa multi-quantile monotona**:
   Estrae le rappresentazioni ai giorni `future_target_positions` con
   `gather_time_steps` e produce i 3 quantili ordinati (`q0.1 <= q0.5 <= q0.9`)
   in forma residua rispetto a `last_obs` tramite `MonotonicQuantileHead`.

Compromesso OOD: questa flessibilità offre la capacità più alta in-distribution
(`val`/`id`), ma su sequenze molto più lunghe rispetto al train (`ood-s` fino a
126 giorni) l'attenzione dot-product con codifica temporale additiva è più
sensibile a varianza tra seed e length shift, rendendo il modello
particolarmente efficace quando combinato in ensemble multi-seed e
multi-architettura.

Firma conforme al contratto (docs/batch_contract.md):
    preds = model(batch)    # (B, 3, 3, 3) = (batch, step, indice, quantile)
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn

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


class _GatedInputBlock(nn.Module):
    """Blocco di ingresso giornaliero con gating residuo stile TFT opzionale (`use_gating`).

    Flusso con `use_gating=True`:
      h = Dropout(GELU(LayerNorm(Linear(step_feats) + time_emb)))
      a, b = chunk(Linear(h), 2)
      out = LayerNorm(h + Dropout(a * sigmoid(b)))

    Con `use_gating=False` (ablation): mantiene la sola proiezione lineare
    `h`, permettendo di misurare sui dati se il gating GLU aiuta davvero.
    """

    def __init__(self, in_dim: int, d_model: int, dropout: float, use_gating: bool = True) -> None:
        super().__init__()
        self.use_gating = bool(use_gating)
        self.in_proj = nn.Linear(in_dim, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        # Gated Linear Unit opzionale: contenuto `a` e porta `b` (passata in sigmoid).
        if self.use_gating:
            self.gate_proj: nn.Linear | None = nn.Linear(d_model, 2 * d_model)
            self.out_norm: nn.LayerNorm | None = nn.LayerNorm(d_model)
        else:
            self.gate_proj = None
            self.out_norm = None

    def forward(
        self,
        step_feats: torch.Tensor,
        time_emb: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        # step_feats: (B, T, 2F + 1), time_emb: (B, T, d_model), padding_mask: (B, T)
        h = self.drop(self.act(self.in_norm(self.in_proj(step_feats) + time_emb)))
        if self.gate_proj is not None and self.out_norm is not None:
            content, gate = self.gate_proj(h).chunk(2, dim=-1)
            out = self.out_norm(h + self.drop(content * torch.sigmoid(gate)))
        else:
            out = h
        # Azzeriamo esplicitamente i timestep di padding per sicurezza.
        return out.masked_fill(padding_mask.unsqueeze(-1), 0.0)


class CrossAttentionForecaster(nn.Module):
    """Modello B: Encoder–Decoder Transformer con Cross-Attention e gating stile TFT.

    Args:
        num_features: numero di feature F nel batch (letto dinamicamente).
        d_model: dimensione dei token del Transformer (deve essere pari per
            `ContinuousTimeEncoding` e divisibile per `nhead`).
        nhead: numero di teste di attenzione (es. 4 teste da 16 su d_model=64).
        num_encoder_layers: strati dell'Encoder su `history`.
        num_decoder_layers: strati del Decoder causale con cross-attention su `future`.
        dim_feedforward: dimensione interna del blocco FFN in ciascuno strato.
        dropout: dropout applicato nei blocchi di ingresso, nell'attention e prima della testa.
        residual: se True (default), prevede la variazione rispetto a `last_obs`.
        init_spread: semi-ampiezza iniziale dell'intervallo [q0.1, q0.9].
        delta_t_scale: divisore di `delta_t` dentro `build_step_features`.
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 192,
        dropout: float = 0.15,
        use_gating: bool = True,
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
        if d_model <= 0 or d_model % 2 != 0:
            raise ValueError(f"d_model deve essere un intero pari e positivo, trovato {d_model}.")
        if nhead <= 0 or d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) deve essere divisibile per nhead ({nhead}).")
        if num_encoder_layers <= 0 or num_decoder_layers <= 0:
            raise ValueError("num_encoder_layers e num_decoder_layers devono essere positivi.")
        if dim_feedforward <= 0:
            raise ValueError("dim_feedforward deve essere positivo.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout deve essere in [0, 1).")

        self.num_features = num_features
        self.d_model = d_model
        self.use_trend_features = bool(use_trend_features)
        self.target_col_indices = tuple(target_col_indices) if target_col_indices is not None else None
        self.delta_t_scale = delta_t_scale

        in_dim = step_feature_dim(num_features)  # 2F + 1 canali per giorno

        # Codifica sinusoidale continua di delta_t (zero parametri, valida oltre 150 giorni).
        self.time_encoding = ContinuousTimeEncoding(d_model)

        # Blocchi di ingresso separati per passato (con 3 clear-sky) e futuro (solo meteo/calendario).
        self.history_in = _GatedInputBlock(in_dim, d_model, dropout, use_gating=use_gating)
        self.future_in = _GatedInputBlock(in_dim, d_model, dropout, use_gating=use_gating)

        # Encoder Transformer su `history` (Pre-LayerNorm per training stabile senza warmup).
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        # Decoder Transformer su `future` (self-attention causale + cross-attention su `history`).
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer,
            num_layers=num_decoder_layers,
            norm=nn.LayerNorm(d_model),
        )

        # Normalizzazione sui 3 passi target e testa multi-quantile monotona
        # (con 3 piccole teste non lineari dedicate per NDVI, GNDVI ed EVI).
        # Se `use_trend_features` è attivo, affianchiamo i trend fisici (ΔI, ΔI/Δt) prima della testa.
        self.out_norm = nn.LayerNorm(d_model)
        self.out_drop = nn.Dropout(dropout)
        self.trend_norm = nn.LayerNorm(TREND_FEATURE_DIM) if self.use_trend_features else None
        head_in_dim = d_model + (TREND_FEATURE_DIM if self.use_trend_features else 0)
        self.head = MonotonicQuantileHead(
            head_in_dim,
            residual=residual,
            init_spread=init_spread,
            head_hidden_dim=head_hidden_dim,
            condition_on_last_obs=condition_on_last_obs,
        )

    @staticmethod
    def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """Maschera triangolare superiore (T_f, T_f) bool: True = posizione futura bloccata.

        Con `diagonal=1` la diagonale resta False (ogni giorno può guardare se
        stesso e i giorni precedenti), mentre ogni giorno successivo è True.
        """
        return torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1)

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        history = batch["history"]
        F = history.shape[-1]
        if F != self.num_features:
            raise ValueError(
                f"Il batch ha {F} feature ma il modello è stato creato con num_features={self.num_features}."
            )

        h_pad = batch["history_padding_mask"]  # (B, T_h), True = padding
        f_pad = batch["future_padding_mask"]   # (B, T_f), True = padding

        # --- 1. Input mask-aware + codifica temporale continua + gating stile TFT.
        h_step = build_step_features(
            history, batch["history_mask"], batch["history_delta_t"], h_pad, self.delta_t_scale
        )
        f_step = build_step_features(
            batch["future"], batch["future_mask"], batch["future_delta_t"], f_pad, self.delta_t_scale
        )
        h_time = self.time_encoding(batch["history_delta_t"], h_pad)
        f_time = self.time_encoding(batch["future_delta_t"], f_pad)

        h_tok = self.history_in(h_step, h_time, h_pad)  # (B, T_h, d_model)
        f_tok = self.future_in(f_step, f_time, f_pad)   # (B, T_f, d_model)

        # --- 2. Encoder su history (bidirezionale, ignora il padding).
        memory = self.encoder(h_tok, src_key_padding_mask=h_pad)  # (B, T_h, d_model)

        # --- 3. Decoder su future (self-attention causale + cross-attention su memory).
        causal_mask = self._causal_mask(f_tok.shape[1], f_tok.device)
        dec_out = self.decoder(
            tgt=f_tok,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=f_pad,
            memory_key_padding_mask=h_pad,
        )  # (B, T_f, d_model)

        # --- 4. Lettura nei 3 giorni target (+ trend storici) e testa multi-quantile.
        target_repr = gather_time_steps(dec_out, batch["future_target_positions"])  # (B, 3, d_model)
        target_repr = self.out_drop(self.out_norm(target_repr))
        if self.trend_norm is not None:
            trends = self.trend_norm(
                extract_clear_sky_trends(batch, self.delta_t_scale, self.target_col_indices)
            )  # (B, 24)
            target_repr = torch.cat([target_repr, trends.unsqueeze(1).expand(-1, N_FUTURE, -1)], dim=-1)
        return self.head(target_repr, batch["last_obs"])                            # (B, 3, 3, 3)
