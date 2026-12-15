# Tuning degli iperparametri (`val`-only)

Studio sistematico di ricerca e verifica degli iperparametri per tutte e 4 le famiglie di modelli del progetto (`gbdt`, `residual_mlp`, `gru_encdec`, `transformer`), eseguito tramite [`src/hyperparam_tuning.py`](../src/hyperparam_tuning.py) **esclusivamente sui dati di addestramento (`train`) e validazione interna (`val`)** delle 31 aree `crop >= 60%`.

---

## 1. Protocollo sperimentale e garanzia anti-leakage

- **Isolamento totale dai test set**: il modulo costruisce i DataLoader con `build_dataloaders(cfg, splits=("train", "val"))` e non apre né valuta mai `id`, `ood_s` o `ood_t` (verificato staticamente e via test unitario in [`tests/test_hyperparam_tuning.py`](../tests/test_hyperparam_tuning.py)).
- **Metrica primaria di selezione**: `val_pinball` media sui 3 indici (NDVI, GNDVI, EVI) e sui 3 quantili `(0.1, 0.5, 0.9)`, calcolata sulla **scala originale** tramite [`src/metrics.py`](../src/metrics.py) senza calibrazione CQR post-hoc (così la classifica riflette la qualità probabilistica diretta del modello).
- **Configurazione iniziale (`H0_default`)**: gli iperparametri di partenza in [`config.yaml`](../config.yaml) sono dimensionati sui vincoli del dataset e sulla letteratura standard (architetture neurali compatte a 2 layer per limitare l'overfitting geografico sulle 20 aree di `train`, ottimizzazione `AdamW` con `lr: 1e-3` e scheduler `cosine`, e default di `HistGradientBoostingRegressor` con regolarizzazione moderata `min_samples_leaf: 50`, `l2_regularization: 1.0`, `max_features: 0.8`).
- **Disegno a due stadi**:
  - **Stage A (`screen`, `seed = 42`)**: variazione di un asse alla volta attorno alla configurazione di default `H0_default` ([`config.yaml`](../config.yaml)); per `H0_default` il sistema verifica l'esatta corrispondenza di configurazione con `runs/<famiglia>_seed42/best.pt` e riusa il checkpoint esistente senza riaddestrare (`reused_baseline = True`).
  - **Stage B (`confirm`, `seed = 42, 43, 44`)**: se almeno un challenger batte `H0_default` nello screening, il miglior challenger e `H0_default` vengono valutati su tutti e 3 i seed (`42, 43, 44`) per verificare se il guadagno supera la varianza stocastica tra seed (`beats_h0_gt_1std`).
- **Immutabilità della configurazione pubblicata**: né [`config.yaml`](../config.yaml) né il bundle finale in [`checkpoints/ensemble_4arch/`](../checkpoints/ensemble_4arch/manifest.json) vengono modificati automaticamente dal tuning.

Tutti i dati completi sono salvati in [`docs/figures/tuning/tuning_val.csv`](figures/tuning/tuning_val.csv), [`docs/figures/tuning/tuning_val.json`](figures/tuning/tuning_val.json) e [`docs/figures/tuning/tuning_confirm_val.csv`](figures/tuning/tuning_confirm_val.csv).

---

## 2. Stage A — Screening su `val` (`seed = 42`, scala originale)

### `gbdt` (`QuantileGBDTModel`)

| Configurazione | Modifica rispetto a `H0` | `val` Pinball | `val` CRPS | `val` MASE | `val` MAE | `val` RMSE | `val` Cop. 80% | Tempo (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `G3_minleaf100` | `min_samples_leaf: 100` | **0.01377** | **0.02473** | 0.7253 | 0.0410 | 0.0706 | 0.705 | 79.8 |
| `G5_l2_5` | `l2_regularization: 5.0` | 0.01380 | 0.02476 | 0.7253 | 0.0410 | 0.0706 | 0.705 | 58.1 |
| `G4_lr003` | `learning_rate: 0.03, max_iter: 450` | 0.01380 | 0.02477 | 0.7260 | 0.0410 | 0.0707 | 0.713 | 800.8 |
| `H0_default` *(riuso)* | Default (`max_leaf_nodes: 31, min_samples_leaf: 50, lr: 0.05`) | 0.01381 | 0.02478 | 0.7253 | 0.0410 | 0.0706 | 0.704 | 56.2 |
| `G1_leaves15` | `max_leaf_nodes: 15` | 0.01385 | 0.02491 | 0.7336 | 0.0415 | 0.0713 | 0.725 | 60.7 |
| `G2_leaves63` | `max_leaf_nodes: 63` | 0.01386 | 0.02479 | **0.7220** | **0.0408** | **0.0701** | 0.701 | 69.2 |

### `residual_mlp` (`ResidualMLPBaseline`)

| Configurazione | Modifica rispetto a `H0` | Parametri | Best ep. | `val` Pinball | `val` CRPS | `val` MASE | `val` MAE | `val` RMSE | `val` Cop. 80% | Tempo (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M4_drop02` | `dropout: 0.2` | 51.620 | 26 | **0.01317** | **0.02376** | **0.7040** | **0.0398** | 0.0665 | 0.748 | 86.6 |
| `H0_default` *(riuso)* | Default (`hidden_dim: 128, layers: 2, dropout: 0.1, lr: 1e-3`) | 51.620 | 31 | 0.01324 | 0.02385 | 0.7045 | **0.0398** | **0.0665** | 0.733 | 259.9 |
| `M3_layers3` | `num_layers: 3` | 68.388 | 13 | 0.01338 | 0.02414 | 0.7151 | 0.0404 | 0.0672 | 0.752 | 59.0 |
| `M5_lr5e4` | `training.learning_rate: 5e-4` | 51.620 | 20 | 0.01339 | 0.02414 | 0.7143 | 0.0404 | 0.0671 | 0.732 | 72.4 |
| `M2_width256` | `hidden_dim: 256` | 135.972 | 12 | 0.01343 | 0.02423 | 0.7181 | 0.0406 | 0.0671 | 0.749 | 57.7 |
| `M1_width64` | `hidden_dim: 64` | 21.732 | 17 | 0.01346 | 0.02428 | 0.7192 | 0.0407 | 0.0672 | 0.777 | 58.0 |

### `gru_encdec` (`EncoderDecoderGRU`)

| Configurazione | Modifica rispetto a `H0` | Parametri | Best ep. | `val` Pinball | `val` CRPS | `val` MASE | `val` MAE | `val` RMSE | `val` Cop. 80% | Tempo (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R3_drop015` | `dropout: 0.15` | 199.321 | 17 | **0.01325** | **0.02386** | **0.7035** | **0.0398** | **0.0670** | 0.740 | 534.7 |
| `H0_default` *(riuso)* | Default (`hidden_dim: 64, dropout: 0.25, lr: 1e-3`) | 199.321 | 14 | 0.01331 | 0.02396 | 0.7069 | 0.0399 | **0.0670** | 0.741 | 871.3 |
| `R4_lr5e4` | `training.learning_rate: 5e-4` | 199.321 | 25 | 0.01334 | 0.02401 | 0.7084 | 0.0400 | 0.0676 | 0.738 | 1713.8 |
| `R1_hid48` | `hidden_dim: 48` | 116.457 | 11 | 0.01350 | 0.02434 | 0.7201 | 0.0407 | 0.0690 | 0.766 | 337.3 |
| `R2_hid96` | `hidden_dim: 96` | 432.633 | 10 | 0.01352 | 0.02440 | 0.7239 | 0.0409 | 0.0683 | 0.762 | 565.4 |

### `transformer` (`CrossAttentionForecaster`)

| Configurazione | Modifica rispetto a `H0` | Parametri | Best ep. | `val` Pinball | `val` CRPS | `val` MASE | `val` MAE | `val` RMSE | `val` Cop. 80% | Tempo (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H0_default` *(riuso)* | Default (`d_model: 64, d_ff: 192, dropout: 0.15, lr: 1e-3`) | 234.329 | 22 | **0.01315** | **0.02367** | **0.6977** | **0.0394** | **0.0669** | 0.731 | 1226.3 |
| `T2_d96` | `d_model: 96, dim_feedforward: 288` | 509.721 | 13 | 0.01320 | 0.02382 | 0.7066 | 0.0399 | 0.0674 | 0.775 | 1839.1 |
| `T3_drop025` | `dropout: 0.25` | 234.329 | 17 | 0.01325 | 0.02392 | 0.7091 | 0.0401 | 0.0672 | 0.770 | 1530.0 |
| `T4_lr5e4` | `training.learning_rate: 5e-4` | 234.329 | 24 | 0.01331 | 0.02396 | 0.7066 | 0.0399 | 0.0671 | 0.721 | 1983.8 |
| `T1_d48` | `d_model: 48, dim_feedforward: 144` | 136.569 | 8 | 0.01338 | 0.02415 | 0.7164 | 0.0405 | 0.0682 | 0.791 | 1080.0 |

---

## 3. Stage B — Conferma multi-seed su `val` (`seed = 42, 43, 44`)

Per `transformer`, `H0_default` è risultato primo già nello screening, quindi non è stato necessario eseguire lo Stage B. Per le altre tre famiglie, il miglior challenger è stato confermato sui 3 seed (`42, 43, 44`):

| Famiglia | Configurazione | `val` Pinball (media ± std) | `val` CRPS (media ± std) | `val` MASE (media ± std) | `val` Cop. 80% (media ± std) | $\Delta$ Pinball vs `H0` | Oltre 1$\sigma$ combinata |
|---|---|---:|---:|---:|---:|---:|:---:|
| `gbdt` | `G3_minleaf100` | **0.013770 ± 0.000006** | **0.02472 ± 0.00001** | **0.7251 ± 0.0002** | 0.705 ± 0.000 | `-0.000050` | **Sì** |
| `gbdt` | `H0_default` | 0.013820 ± 0.000006 | 0.02479 ± 0.00002 | 0.7263 ± 0.0008 | 0.707 ± 0.004 | `0.000000` | — |
| `residual_mlp` | `M4_drop02` | **0.013304 ± 0.000211** | **0.02401 ± 0.00039** | **0.7116 ± 0.0121** | 0.768 ± 0.019 | `-0.000053` | No |
| `residual_mlp` | `H0_default` | 0.013357 ± 0.000104 | 0.02410 ± 0.00022 | 0.7139 ± 0.0085 | 0.748 ± 0.016 | `0.000000` | — |
| `gru_encdec` | `R3_drop015` | **0.013397 ± 0.000137** | **0.02415 ± 0.00028** | **0.7140 ± 0.0099** | 0.761 ± 0.018 | `-0.000059` | No |
| `gru_encdec` | `H0_default` | 0.013455 ± 0.000127 | 0.02424 ± 0.00026 | 0.7161 ± 0.0099 | 0.752 ± 0.027 | `0.000000` | — |

---

## 4. Lettura critica dei risultati

1. **Le configurazioni di default `H0` in `config.yaml` sono già nell'intorno ottimale su `val`**:
   - Per **`transformer`**, `H0_default` batte direttamente tutte le varianti nello screening (sia la riduzione di capacità `T1_d48` sia l'espansione `T2_d96`, il dropout maggiore `T3_drop025` e il LR dimezzato `T4_lr5e4`).
   - Per **`residual_mlp`** e **`gru_encdec`**, i rispettivi migliori challenger (`M4_drop02` e `R3_drop015`) ottengono uno scarto medio minuscolo su 3 seed (`-0.000053` e `-0.000059` Pinball, circa `0,4%`), ampiamente dentro la deviazione standard tra seed (`±0.00010`–`±0.00021`). Inoltre `M4_drop02` raddoppia la varianza tra seed (`std 0.000211` vs `0.000104`, con `seed43` fermato all'epoca 5) e peggiora leggermente l'RMSE medio (`0.0675` vs `0.0672`).
   - Per **`gru_encdec`**, `R2_hid96` (`432.633` parametri) peggiora chiaramente rispetto a `H0` (`hidden_dim: 64`, `0.01352` vs `0.01331`), confermando anche su `val` l'utilità di contenere la capacità del modello ricorrente; analogamente `R1_hid48` perde capacità rappresentativa (`0.01350`).
2. **`gbdt` mostra l'unico miglioramento statisticamente netto ma di entità marginale**: `G3_minleaf100` (`min_samples_leaf: 100`) riduce la Pinball su tutti e 3 i seed in modo molto stabile (`std = 0.000006`, oltre 1$\sigma$ combinata), ma il guadagno assoluto è solo `-0.000050` Pinball (`~0,36%`, `-0.0012` MASE). Pertanto i default `H0` di `config.yaml` vengono confermati per l'addestramento 5-fold del bundle finale `checkpoints/ensemble_4arch/`, documentando in modo trasparente la robustezza delle scelte progettuali.

---

## 5. Riproduzione

```bash
# Screening e conferma multi-seed su tutte e 4 le famiglie (solo train/val)
python -m src.hyperparam_tuning --families gbdt residual_mlp --stage all
python -m src.hyperparam_tuning --families gru_encdec --stage all
python -m src.hyperparam_tuning --families transformer --stage all

# Verifica sintetica veloce senza DATA/
python -m src.hyperparam_tuning --dummy --families gbdt --stage all --confirm-seeds 42 43
```
