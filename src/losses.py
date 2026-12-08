"""Funzioni di perdita probabilistiche per la previsione multi-quantile.

Il modello non prevede un solo valore per ogni indice e step futuro, ma tre
quantili (0.1, 0.5, 0.9). Per addestrarlo serve una loss che premi insieme:

- la calibrazione: il valore vero deve cadere sotto q0.1 circa nel 10% dei casi
  e sotto q0.9 circa nel 90% dei casi;
- la precisione: a parità di calibrazione, gli intervalli devono essere stretti.

La Pinball Loss (o quantile loss) fa esattamente questo. Per un quantile tau:

    L_tau(y, q) = max( tau * (y - q), (tau - 1) * (y - q) )

È asimmetrica: con tau = 0.9 stare sotto al valore vero costa 9 volte più che
stare sopra, quindi la rete impara a spingere q0.9 verso l'alto finché solo il
10% dei valori veri lo supera. Con tau = 0.5 è simmetrica (metà del MAE) e
porta alla mediana.

Convenzioni di forma (vedi docs/batch_contract.md):
    preds        (B, H, C, Q) = (batch, step futuro, indice, quantile)
    target       (B, H, C)
    target_mask  (B, H, C)    bool, True = target mancante (escluso dalla loss)

Uso tipico nel training loop:

    criterion = build_loss(cfg)
    loss = criterion(preds, batch["target"], batch["target_mask"])
    loss.backward()
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn

from src.contract import QUANTILES

# Modalità di riduzione supportate dalla loss.
_REDUCTIONS = ("mean", "sum", "none")


def _check_quantiles(quantiles: Sequence[float]) -> None:
    """Controlla che i quantili siano strettamente compresi tra 0 e 1 e crescenti."""
    q = list(quantiles)
    if not q:
        raise ValueError("La lista dei quantili è vuota.")
    if any(not 0.0 < x < 1.0 for x in q):
        raise ValueError(f"I quantili devono essere in (0, 1), trovati {q}.")
    if any(b <= a for a, b in zip(q, q[1:])):
        raise ValueError(f"I quantili devono essere strettamente crescenti, trovati {q}.")


def _validate_sample_weights(
    sample_weights: torch.Tensor,
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Valida e converte i pesi per campione `(B,)` sullo stesso device/dtype delle predizioni."""
    if not isinstance(sample_weights, torch.Tensor):
        raise TypeError(f"sample_weights deve essere un torch.Tensor, trovato {type(sample_weights)}.")
    if sample_weights.ndim != 1 or sample_weights.shape[0] != batch_size:
        raise ValueError(
            f"sample_weights deve avere shape ({batch_size},), trovato {tuple(sample_weights.shape)}."
        )
    if not torch.isfinite(sample_weights).all():
        raise ValueError("sample_weights contiene valori non finiti (NaN o Inf).")
    if (sample_weights < 0.0).any():
        raise ValueError("sample_weights non può contenere valori negativi.")
    return sample_weights.to(device=device, dtype=dtype)


def pinball_loss(
    preds: torch.Tensor,
    target: torch.Tensor,
    quantiles: torch.Tensor | Sequence[float] = QUANTILES,
    target_mask: torch.Tensor | None = None,
    reduction: str = "mean",
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pinball Loss sui quantili, con esclusione dei target mancanti e pesatura opzionale per campione.

    Args:
        preds: predizioni (B, H, C, Q); l'ultimo asse segue l'ordine di `quantiles`.
        target: valori veri (B, H, C), nella stessa scala di `preds`.
        quantiles: livelli dei quantili, lunghezza Q (default 0.1, 0.5, 0.9).
        target_mask: (B, H, C) bool, True = target mancante. Se None, tutti validi.
        reduction: "mean" = media sugli elementi validi (default, usata in training);
            "sum" = somma sugli elementi validi;
            "none" = tensore (B, H, C, Q) con zeri sulle posizioni mascherate.
        sample_weights: tensore opzionale (B,) con pesi non negativi per campione
            (es. pesatura temperata per area per mitigare lo sbilanciamento geografico).

    Returns:
        Uno scalare per "mean"/"sum", un tensore (B, H, C, Q) per "none".
    """
    if reduction not in _REDUCTIONS:
        raise ValueError(f"reduction deve essere uno tra {_REDUCTIONS}, trovato {reduction!r}.")

    # --- Controlli di forma: un errore chiaro qui evita broadcasting silenziosi sbagliati.
    if preds.ndim != 4:
        raise ValueError(f"preds deve avere 4 dimensioni (B, H, C, Q), trovato {tuple(preds.shape)}.")
    if tuple(target.shape) != tuple(preds.shape[:-1]):
        raise ValueError(
            f"target {tuple(target.shape)} incompatibile con preds {tuple(preds.shape)}: "
            "atteso target con shape preds.shape[:-1]."
        )
    if target_mask is not None and tuple(target_mask.shape) != tuple(target.shape):
        raise ValueError(
            f"target_mask {tuple(target_mask.shape)} deve avere la stessa shape di target {tuple(target.shape)}."
        )

    weights_4d: torch.Tensor | None = None
    if sample_weights is not None:
        weights_4d = _validate_sample_weights(
            sample_weights, preds.shape[0], device=preds.device, dtype=preds.dtype
        ).view(-1, 1, 1, 1)

    # --- Quantili come tensore sullo stesso device/dtype delle predizioni, shape (Q,).
    if not isinstance(quantiles, torch.Tensor):
        _check_quantiles(quantiles)
        quantiles = torch.tensor(list(quantiles))
    quantiles = quantiles.to(device=preds.device, dtype=preds.dtype)
    if quantiles.numel() != preds.shape[-1]:
        raise ValueError(
            f"Numero di quantili ({quantiles.numel()}) diverso dall'ultima dimensione di preds ({preds.shape[-1]})."
        )

    # --- Errore y - q per ogni quantile: target (B, H, C) -> (B, H, C, 1) per il broadcasting.
    errors = target.unsqueeze(-1) - preds  # (B, H, C, Q)

    # --- Esclusione dei target mancanti.
    # Azzeriamo l'errore PRIMA di calcolare la loss (invece di filtrare dopo):
    # così anche un eventuale NaN in un target mascherato non produce NaN né
    # gradienti spuri, e le posizioni mascherate ricevono gradiente esattamente 0.
    if target_mask is not None:
        valid = (~target_mask).unsqueeze(-1).expand_as(errors)  # (B, H, C, Q)
        errors = torch.where(valid, errors, torch.zeros_like(errors))
    else:
        valid = None

    # --- Pinball: tau * e se e >= 0 (sottostima), (tau - 1) * e se e < 0 (sovrastima).
    loss = torch.maximum(quantiles * errors, (quantiles - 1.0) * errors)  # (B, H, C, Q)
    if weights_4d is not None:
        loss = loss * weights_4d

    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()

    # reduction == "mean": media (eventualmente pesata) solo sugli elementi validi.
    if weights_4d is not None:
        valid_mask = valid if valid is not None else torch.ones_like(loss, dtype=torch.bool)
        denom = (weights_4d.expand_as(loss) * valid_mask.to(loss.dtype)).sum()
        if denom.item() <= 0.0:
            return loss.sum() * 0.0
        return loss.sum() / denom

    n_valid = loss.numel() if valid is None else int(valid.sum().item())
    if n_valid == 0:
        # Nessun target valido nel batch: loss nulla ma ancora collegata al grafo,
        # così backward() non fallisce e non introduce NaN (0 / 0).
        return loss.sum() * 0.0
    return loss.sum() / n_valid


def index_coupling_penalty(
    preds: torch.Tensor,
    last_obs: torch.Tensor,
    target_mask: torch.Tensor | None = None,
    median_quantile_idx: int = 1,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Penalità opzionale di coerenza fisica tra le variazioni di NDVI e GNDVI.

    Calcola la media di |Δq0.5_NDVI - Δq0.5_GNDVI|, dove Δq0.5_c = q0.5_c - last_obs_c.
    Scoraggia traiettorie fisicamente implausibili (es. NDVI che sale bruscamente
    mentre GNDVI crolla nello stesso intervallo), senza forzare NDVI == GNDVI.

    Usata solo quando `training.coupling_weight > 0` (di default è spenta a 0.0).
    """
    if preds.ndim != 4 or preds.shape[2] < 2:
        raise ValueError(
            f"index_coupling_penalty richiede preds (B, H, C>=2, Q), trovato {tuple(preds.shape)}."
        )
    if last_obs.ndim != 2 or last_obs.shape[0] != preds.shape[0] or last_obs.shape[1] < 2:
        raise ValueError(
            f"last_obs deve avere shape ({preds.shape[0]}, C>=2), trovato {tuple(last_obs.shape)}."
        )

    weights_2d: torch.Tensor | None = None
    if sample_weights is not None:
        weights_2d = _validate_sample_weights(
            sample_weights, preds.shape[0], device=preds.device, dtype=preds.dtype
        ).unsqueeze(-1)

    # Mediana prevista per NDVI (indice 0) e GNDVI (indice 1) rispetto all'ultimo valore osservato.
    delta_ndvi = preds[:, :, 0, median_quantile_idx] - last_obs[:, 0:1]    # (B, H)
    delta_gndvi = preds[:, :, 1, median_quantile_idx] - last_obs[:, 1:2]   # (B, H)
    diff = (delta_ndvi - delta_gndvi).abs()                                # (B, H)
    if weights_2d is not None:
        diff = diff * weights_2d

    if target_mask is not None:
        # La coppia è valida solo se entrambi i target NDVI e GNDVI sono presenti.
        valid = (~target_mask[:, :, 0]) & (~target_mask[:, :, 1])
        diff = torch.where(valid, diff, torch.zeros_like(diff))
        if weights_2d is not None:
            denom = (weights_2d.expand_as(diff) * valid.to(diff.dtype)).sum()
            if denom.item() <= 0.0:
                return diff.sum() * 0.0
            return diff.sum() / denom
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return diff.sum() * 0.0
        return diff.sum() / n_valid

    if weights_2d is not None:
        denom = weights_2d.expand_as(diff).sum()
        if denom.item() <= 0.0:
            return diff.sum() * 0.0
        return diff.sum() / denom
    return diff.mean()


class PinballLoss(nn.Module):
    """Versione nn.Module della Pinball Loss, da usare come criterio nel training.

    I quantili sono salvati come buffer: si spostano automaticamente su GPU con
    `criterion.to(device)` e non sono parametri addestrabili.

    Opzione `coupling_weight` (default 0.0 = spenta):
    se > 0, aggiunge `coupling_weight * |Δq0.5_NDVI - Δq0.5_GNDVI|` per
    sperimentare la coerenza fisica tra NDVI e GNDVI (esperimento opzionale).
    """

    def __init__(
        self,
        quantiles: Sequence[float] = QUANTILES,
        reduction: str = "mean",
        coupling_weight: float = 0.0,
    ) -> None:
        super().__init__()
        _check_quantiles(quantiles)
        if reduction not in _REDUCTIONS:
            raise ValueError(f"reduction deve essere uno tra {_REDUCTIONS}, trovato {reduction!r}.")
        if coupling_weight < 0.0:
            raise ValueError(f"coupling_weight deve essere >= 0.0, trovato {coupling_weight}.")
        if coupling_weight > 0.0 and reduction != "mean":
            raise ValueError("coupling_weight > 0 è supportato solo con reduction='mean'.")

        self.reduction = reduction
        self.coupling_weight = float(coupling_weight)
        self.register_buffer("quantiles", torch.tensor(list(quantiles), dtype=torch.float32))
        # Indice del quantile più vicino alla mediana (0.5), usato dall'eventuale coupling.
        q_list = list(quantiles)
        self._median_idx = min(range(len(q_list)), key=lambda i: abs(q_list[i] - 0.5))

    def forward(
        self,
        preds: torch.Tensor,
        target: torch.Tensor,
        target_mask: torch.Tensor | None = None,
        last_obs: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = pinball_loss(
            preds,
            target,
            self.quantiles,
            target_mask,
            self.reduction,
            sample_weights=sample_weights,
        )
        if self.coupling_weight > 0.0:
            if last_obs is None:
                raise ValueError(
                    "PinballLoss con coupling_weight > 0 richiede `last_obs` per calcolare ΔNDVI e ΔGNDVI."
                )
            loss = loss + self.coupling_weight * index_coupling_penalty(
                preds,
                last_obs,
                target_mask,
                median_quantile_idx=self._median_idx,
                sample_weights=sample_weights,
            )
        return loss


def build_loss(cfg: Mapping[str, Any] | None = None) -> nn.Module:
    """Crea la loss indicata in config.yaml (chiave `training.loss`).

    I quantili vengono letti da `task.quantiles`, e l'eventuale penalità di
    coerenza NDVI/GNDVI da `training.coupling_weight` (default 0.0 = spenta).
    """
    cfg = cfg or {}
    tcfg = cfg.get("training", {})
    name = str(tcfg.get("loss", "pinball")).lower()
    quantiles = cfg.get("task", {}).get("quantiles", QUANTILES)
    coupling_weight = float(tcfg.get("coupling_weight", 0.0))

    if name == "pinball":
        return PinballLoss(quantiles=quantiles, coupling_weight=coupling_weight)
    raise ValueError(f"Loss non supportata: {name!r}. Disponibili: 'pinball'.")
