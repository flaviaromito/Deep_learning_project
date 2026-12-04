# Studio ablativo

Questo documento raccoglie l'analisi ablativa sistematica eseguita dopo l'allineamento al protocollo ufficiale del corso (**31 aree train con `crop >= 60%`**, partizione **80/20** su `val`, **seed fisso 42** per tutti gli esperimenti controllati e valutazione con [`src/metrics.py`](../src/metrics.py)).

L'obiettivo è misurare il contributo marginale di ciascuna scelta progettuale — covariate future, feature biofisiche di dominio, codifica temporale continua `Δt`, rimozione di `wind`, formulazione residuale, regolarizzazione di accoppiamento fisico `NDVI–GNDVI`, gating GLU nel Transformer, calibrazione post-hoc CQR e aggregazione multi-architettura/multi-seed — sugli stessi quattro split (`val`, `id`, `ood_s`, `ood_t`).

---

## 1. Setup sperimentale

- **Perimetro dei dati**: 31 aree train filtrate in [`configs/train_crop60_tiles.txt`](../configs/train_crop60_tiles.txt) (`data.val_fraction: 0.20`, `data.val_split_seed: 42`), `F = 30` feature di default (`drop_features: [wind]`, `10` feature di dominio biofisico, `add_delta_t: true`).
- **Modello di riferimento per le ablazioni su input/loss**: `residual_mlp_seed42` (modello veloce, ~40s/run su CPU, con prestazioni allineate alle architetture sequenziali su `id`/`ood_s`/`ood_t`), così da isolare il segnale netto di ogni modifica senza introdurre varianza dovuta al cambio di architettura.
- **Modello di riferimento per il gating**: `transformer_seed42` (`use_gating: true`) confrontato con `abl_transformer_no_gating` (`use_gating: false`).
- **Configurazioni e log**: i 7 file YAML dedicati si trovano in [`configs/ablations_crop60/`](../configs/ablations_crop60/); i risultati completi delle 7 ablazioni rispetto ai rispettivi riferimenti sono salvati in `runs/eval_summary_ablations/summary.md` e `summary.csv`.
- **Metriche**: `RMSE`, `MAE`, `WMAPE`, `MASE` (persistenza = `1.000` sullo stesso split), `Pinball`, `CRPS` e `Copertura 80%` (nominale `0.800`). Tutti i valori della sezione 2 e 3 si riferiscono all'output grezzo prima della calibrazione CQR per misurare sia accuratezza sia calibrazione nativa.

---

## 2. Ablazioni su `residual_mlp` (Input, Feature Engineering, Architettura e Loss)

### 2.1 Varianti valutate

| Esperimento | Config YAML | Modifica rispetto a `config.yaml` (`residual_mlp`, `seed: 42`) | Ipotesi verificata |
|---|---|---|---|
| `residual_mlp_seed42` *(ref)* | [`config.yaml`](../config.yaml) | Configurazione completa (`F = 30`, 10 domain + trend, `Δt`, `residual: true`, `coupling_weight: 0.0`) | Riferimento base |
| `abl_mlp_no_future_meteo` | [`abl_mlp_no_future_meteo.yaml`](../configs/ablations_crop60/abl_mlp_no_future_meteo.yaml) | `preprocessing.use_future_meteo: false` | Valore delle covariate meteo future (nonostante il rumore sintetico) |
| `abl_mlp_no_domain_no_trends` | [`abl_mlp_no_domain_no_trends.yaml`](../configs/ablations_crop60/abl_mlp_no_domain_no_trends.yaml) | `preprocessing.domain_features: []`, `use_trend_features: false` | Impatto netto di VPD, GDD, stress idrico/termico, `CI_green` e trend interni |
| `abl_mlp_no_delta_t` | [`abl_mlp_no_delta_t.yaml`](../configs/ablations_crop60/abl_mlp_no_delta_t.yaml) | `preprocessing.add_delta_t: false` | Effetto della codifica temporale continua in giorni (`Δt`) |
| `abl_mlp_with_wind` | [`abl_mlp_with_wind.yaml`](../configs/ablations_crop60/abl_mlp_with_wind.yaml) | `preprocessing.drop_features: []` (`wind` mantenuto, `F = 31`) | Verifica sulle 31 aree della rimozione di `wind` |
| `abl_mlp_no_residual` | [`abl_mlp_no_residual.yaml`](../configs/ablations_crop60/abl_mlp_no_residual.yaml) | `model.params.residual_mlp.residual: false` *(mantiene `condition_on_last_obs: true`)* | Guadagno della formulazione residuale ($\Delta$ rispetto a `last_obs`) |
| `abl_mlp_coupling_01` | [`abl_mlp_coupling_01.yaml`](../configs/ablations_crop60/abl_mlp_coupling_01.yaml) | `training.coupling_weight: 0.1` | Effetto della penalità di coerenza $\Delta\mathrm{NDVI}$–$\Delta\mathrm{GNDVI}$ |

### 2.2 Risultati completi su `val`, `id`, `ood_s`, `ood_t`

| Esperimento | Split | RMSE | MAE | WMAPE | MASE | Pinball | CRPS | Copertura 80% |
|---|---|---|---|---|---|---|---|---|
| `residual_mlp_seed42` *(ref)* | `val` | 0.0676 | 0.0403 | 0.0986 | 0.713 | 0.0133 | 0.0240 | 0.766 |
| `residual_mlp_seed42` *(ref)* | `id` | 0.0862 | 0.0523 | 0.1204 | 0.754 | 0.0175 | 0.0315 | 0.759 |
| `residual_mlp_seed42` *(ref)* | `ood_s` | 0.1128 | 0.0696 | 0.1540 | 0.755 | 0.0233 | 0.0419 | 0.737 |
| `residual_mlp_seed42` *(ref)* | `ood_t` | 0.0937 | 0.0567 | 0.1308 | 0.776 | 0.0192 | 0.0344 | 0.731 |
| `abl_mlp_no_future_meteo` | `val` | 0.0734 | 0.0428 | 0.1046 | 0.758 | 0.0147 | 0.0262 | 0.748 |
| `abl_mlp_no_future_meteo` | `id` | 0.0932 | 0.0564 | 0.1296 | 0.812 | 0.0197 | 0.0349 | 0.723 |
| `abl_mlp_no_future_meteo` | `ood_s` | 0.1197 | 0.0729 | 0.1612 | 0.791 | 0.0257 | 0.0454 | 0.685 |
| `abl_mlp_no_future_meteo` | `ood_t` | 0.0993 | 0.0605 | 0.1397 | 0.827 | 0.0212 | 0.0375 | 0.691 |
| `abl_mlp_no_domain_no_trends` | `val` | 0.0691 | 0.0423 | 0.1036 | 0.748 | 0.0140 | 0.0252 | 0.743 |
| `abl_mlp_no_domain_no_trends` | `id` | 0.0886 | 0.0554 | 0.1274 | 0.798 | 0.0185 | 0.0333 | 0.738 |
| `abl_mlp_no_domain_no_trends` | `ood_s` | 0.1124 | 0.0703 | 0.1558 | 0.763 | 0.0236 | 0.0423 | 0.734 |
| `abl_mlp_no_domain_no_trends` | `ood_t` | 0.0962 | 0.0596 | 0.1375 | 0.817 | 0.0203 | 0.0363 | 0.711 |
| `abl_mlp_no_delta_t` | `val` | 0.0676 | 0.0407 | 0.0996 | 0.720 | 0.0135 | 0.0244 | 0.735 |
| `abl_mlp_no_delta_t` | `id` | 0.0880 | 0.0537 | 0.1233 | 0.773 | 0.0180 | 0.0323 | 0.739 |
| `abl_mlp_no_delta_t` | `ood_s` | 0.1148 | 0.0706 | 0.1561 | 0.766 | 0.0237 | 0.0425 | 0.718 |
| `abl_mlp_no_delta_t` | `ood_t` | 0.0971 | 0.0584 | 0.1347 | 0.800 | 0.0198 | 0.0355 | 0.711 |
| `abl_mlp_with_wind` | `val` | 0.0676 | 0.0405 | 0.0991 | 0.716 | 0.0134 | 0.0241 | 0.778 |
| `abl_mlp_with_wind` | `id` | 0.0865 | 0.0532 | 0.1223 | 0.766 | 0.0178 | 0.0319 | 0.751 |
| `abl_mlp_with_wind` | `ood_s` | 0.1120 | 0.0697 | 0.1542 | 0.757 | 0.0233 | 0.0420 | 0.740 |
| `abl_mlp_with_wind` | `ood_t` | 0.0941 | 0.0573 | 0.1322 | 0.786 | 0.0194 | 0.0347 | 0.736 |
| `abl_mlp_no_residual` | `val` | 0.0665 | 0.0398 | 0.0975 | 0.704 | 0.0132 | 0.0238 | 0.752 |
| `abl_mlp_no_residual` | `id` | 0.0862 | 0.0526 | 0.1208 | 0.758 | 0.0176 | 0.0316 | 0.746 |
| `abl_mlp_no_residual` | `ood_s` | 0.1134 | 0.0696 | 0.1539 | 0.755 | 0.0234 | 0.0420 | 0.725 |
| `abl_mlp_no_residual` | `ood_t` | 0.0951 | 0.0576 | 0.1329 | 0.790 | 0.0196 | 0.0351 | 0.706 |
| `abl_mlp_coupling_01` | `val` | 0.0689 | 0.0414 | 0.1011 | 0.732 | 0.0135 | 0.0245 | 0.761 |
| `abl_mlp_coupling_01` | `id` | 0.0877 | 0.0536 | 0.1231 | 0.772 | 0.0178 | 0.0321 | 0.757 |
| `abl_mlp_coupling_01` | `ood_s` | 0.1130 | 0.0700 | 0.1549 | 0.760 | 0.0233 | 0.0420 | 0.739 |
| `abl_mlp_coupling_01` | `ood_t` | 0.0942 | 0.0573 | 0.1321 | 0.785 | 0.0193 | 0.0346 | 0.735 |

### 2.3 Scarti rispetto a `residual_mlp_seed42` ($\Delta > 0$ su MASE/CRPS = peggioramento; $\Delta < 0$ su Cov80 = perdita di copertura)

| Variante | $\Delta$ MASE (`id` / `ood_s` / `ood_t`) | $\Delta$ CRPS (`id` / `ood_s` / `ood_t`) | $\Delta$ Cov80 (`id` / `ood_s` / `ood_t`) | Interpretazione |
|---|---|---|---|---|
| `abl_mlp_no_future_meteo` | `+0.058` / `+0.036` / `+0.051` | `+0.0034` / `+0.0035` / `+0.0031` | `-3.6` / `-5.2` / `-4.0` pp | **Impatto massimo**: senza meteo futuro il modello perde il segnale driver su tutto l'orizzonte e collassa anche sulla calibrazione OOD. |
| `abl_mlp_no_domain_no_trends` | `+0.044` / `+0.008` / `+0.041` | `+0.0018` / `+0.0004` / `+0.0019` | `-2.1` / `-0.3` / `-2.0` pp | **Secondo impatto**: le 10 feature agrometeo/biofisiche e i trend migliorano nettamente `val`, `id` e l'estrapolazione termica `ood_t`. |
| `abl_mlp_no_delta_t` | `+0.019` / `+0.011` / `+0.024` | `+0.0008` / `+0.0006` / `+0.0011` | `-2.0` / `-1.9` / `-2.0` pp | **Terzo impatto (pulito senza leakage di `Δt`)**: senza alcuna informazione temporale (`Δt` azzerato anche in `_summarize_history`, `_summarize_future_windows` e `extract_clear_sky_trends`) peggiorano **tutte** le metriche su **tutti e 4 gli split** (`val` `+0.007` MASE, `-3.1` pp Cov80; `ood_t` `+0.024` MASE, `+0.0011` CRPS). |
| `abl_mlp_coupling_01` | `+0.018` / `+0.005` / `+0.009` | `+0.0006` / `+0.0001` / `+0.0002` | `-0.2` / `+0.2` / `+0.4` pp | Penalizzare $\Delta\mathrm{NDVI}$–$\Delta\mathrm{GNDVI}$ peggiora tutti e 4 gli split (`val` `+0.019`): il vincolo rigido sopprime la diversa sensibilità alla clorofilla. |
| `abl_mlp_with_wind` | `+0.012` / `+0.002` / `+0.010` | `+0.0004` / `+0.0001` / `+0.0003` | `-0.8` / `+0.3` / `+0.5` pp | Peggiora su tutti gli split in MASE e CRPS (`val` `+0.003`): ri-conferma sulle 31 aree l'esclusione del vento (`drop_features: [wind]`). |
| `abl_mlp_no_residual` | `+0.004` / `0.000` / `+0.014` | `+0.0001` / `+0.0001` / `+0.0007` | `-1.3` / `-1.2` / `-2.5` pp | Con `condition_on_last_obs: true` la rete può comunque apprendere una skip-connection simile, ma senza residualità esplicita peggiora su `ood_t` (`MASE 0.790` vs `0.776`) e perde copertura su tutti gli split. |

---

## 3. Ablazione architetturale su `transformer`: Gating GLU (`use_gating`)

Confronto diretto su `seed: 42` fra `transformer_seed42` (`use_gating: true` stile TFT) e `abl_transformer_no_gating` (`use_gating: false`, [`abl_transformer_no_gating.yaml`](../configs/ablations_crop60/abl_transformer_no_gating.yaml)).

| Esperimento | Split | RMSE | MAE | WMAPE | MASE | Pinball | CRPS | Copertura 80% |
|---|---|---|---|---|---|---|---|---|
| `transformer_seed42` (`use_gating: true`) | `val` | 0.0673 | 0.0398 | 0.0976 | 0.705 | 0.0132 | 0.0238 | **0.786** |
| `abl_transformer_no_gating` (`use_gating: false`) | `val` | 0.0673 | **0.0395** | **0.0968** | **0.699** | 0.0132 | **0.0237** | 0.738 |
| `transformer_seed42` (`use_gating: true`) | `id` | 0.0888 | **0.0527** | **0.1212** | **0.760** | **0.0178** | **0.0319** | **0.772** |
| `abl_transformer_no_gating` (`use_gating: false`) | `id` | **0.0883** | 0.0529 | 0.1216 | 0.763 | 0.0179 | 0.0320 | 0.726 |
| `transformer_seed42` (`use_gating: true`) | `ood_s` | 0.1163 | 0.0710 | 0.1572 | 0.771 | 0.0239 | 0.0429 | **0.740** |
| `abl_transformer_no_gating` (`use_gating: false`) | `ood_s` | **0.1155** | **0.0699** | **0.1548** | **0.760** | 0.0239 | **0.0427** | 0.700 |
| `transformer_seed42` (`use_gating: true`) | `ood_t` | **0.0956** | 0.0578 | 0.1333 | 0.791 | **0.0196** | **0.0351** | **0.750** |
| `abl_transformer_no_gating` (`use_gating: false`) | `ood_t` | 0.0961 | **0.0577** | **0.1329** | **0.790** | 0.0198 | 0.0352 | 0.700 |

- **Convergenza** (`history.json`): con gating GLU il Transformer raggiunge il miglior checkpoint all'**epoca 11** (`best_val_loss: 0.06742`), mentre senza gating impiega più epoche (**epoca 17**, `best_val_loss: 0.06751`).
- **Accuratezza vs calibrazione**: la precisione puntuale è quasi equivalente (leggero vantaggio senza gating su `val` e `ood_s`), ma togliendo il gating GLU la **Copertura 80% pre-CQR cala di 4–5 punti percentuali su tutti e 4 gli split** (`-4.8` pp su `val`, `-4.6` pp su `id`, `-4.0` pp su `ood_s`, `-5.0` pp su `ood_t`).

---

## 4. Ablazioni post-hoc e di aggregazione (CQR ed Ensemble)

Dalla valutazione completa in `runs/eval_summary/summary.md` emergono due ulteriori conferme dirette sui componenti post-addestramento:

### 4.1 Effetto della calibrazione CQR (`modello` vs `modello+cqr`)

Gli offset conformi stimati esclusivamente su `val` lasciano invariati `RMSE`, `MAE`, `WMAPE` e `MASE` (la mediana $q_{0.5}$ non cambia), migliorano o mantengono `Pinball` e `CRPS` e portano la copertura di validazione a `~0.80` recuperando margine anche su `id` e OOD:

| Modello (`seed: 42` / ensemble) | Copertura 80% pre-CQR (`val` / `id` / `ood_s` / `ood_t`) | Copertura 80% `+cqr` (`val` / `id` / `ood_s` / `ood_t`) | Guadagno netto |
|---|---|---|---|
| `residual_mlp_seed42` | `0.766` / `0.759` / `0.737` / `0.731` | `0.801` / `0.784` / `0.759` / `0.757` | `+3.5` / `+2.5` / `+2.2` / `+2.6` pp |
| `gru_encdec_seed42` | `0.735` / `0.712` / `0.686` / `0.693` | `0.800` / `0.764` / `0.731` / `0.744` | `+6.5` / `+5.2` / `+4.5` / `+5.1` pp |
| `transformer_seed42` | `0.786` / `0.772` / `0.740` / `0.750` | `0.805` / `0.787` / `0.753` / `0.764` | `+1.9` / `+1.5` / `+1.3` / `+1.4` pp |
| `ensemble_3seeds` *(9 modelli)* | `0.773` / `0.760` / `0.734` / `0.737` | `0.803` / `0.783` / `0.754` / `0.759` | `+3.0` / `+2.3` / `+2.0` / `+2.2` pp |

### 4.2 Effetto dell'Ensemble: multi-seed vs multi-architettura

Per separare il guadagno dovuto alla sola riduzione di varianza (*multi-seed* sulla stessa architettura) da quello dovuto alla complementarità degli *inductive bias* (*multi-architettura* a parità di numero di modelli = 3), confrontiamo tutte le configurazioni calibrate con CQR (`+cqr`):

| Configurazione | Modelli | `val` MASE / CRPS / Cov80 | `id` MASE / CRPS / Cov80 | `ood_s` MASE / CRPS / Cov80 | `ood_t` MASE / CRPS / Cov80 |
|---|---|---|---|---|---|
| `residual_mlp_seed42+cqr` *(singolo)* | 1 | `0.713` / `0.0240` / `0.801` | `0.754` / `0.0314` / `0.784` | `0.755` / `0.0418` / `0.759` | `0.776` / `0.0343` / `0.757` |
| `gru_encdec_seed42+cqr` *(singolo)* | 1 | `0.713` / `0.0241` / `0.800` | `0.760` / `0.0318` / `0.764` | `0.752` / `0.0421` / `0.731` | `0.789` / `0.0350` / `0.744` |
| `transformer_seed42+cqr` *(singolo)* | 1 | `0.705` / `0.0238` / `0.805` | `0.760` / `0.0318` / `0.787` | `0.771` / `0.0429` / `0.753` | `0.791` / `0.0350` / `0.764` |
| `ens_mlp_3seeds+cqr` *(solo multi-seed)* | 3 | `0.704` / `0.0236` / `0.800` | `0.747` / `0.0311` / `0.782` | `0.745` / `0.0411` / **`0.760`** | `0.770` / `0.0340` / `0.759` |
| `ens_gru_3seeds+cqr` *(solo multi-seed)* | 3 | `0.704` / `0.0237` / **`0.804`** | `0.746` / `0.0312` / `0.772` | `0.742` / `0.0414` / `0.739` | `0.772` / `0.0342` / `0.753` |
| `ens_transformer_3seeds+cqr` *(solo multi-seed)* | 3 | `0.688` / **`0.0231`** / `0.801` | `0.734` / `0.0307` / `0.782` | `0.742` / `0.0413` / `0.746` | `0.771` / `0.0341` / `0.755` |
| `ens_multiarch_seed42+cqr` *(3 arch., seed 42)* | 3 | `0.691` / `0.0232` / **`0.804`** | `0.733` / `0.0306` / **`0.785`** | `0.735` / `0.0408` / `0.758` | `0.763` / `0.0337` / **`0.761`** |
| **`ensemble_3seeds+cqr`** *(3 arch. × 3 seed)* | **9** | **`0.687`** / **`0.0231`** / `0.803` | **`0.728`** / **`0.0303`** / `0.783` | **`0.729`** / **`0.0404`** / `0.754` | **`0.758`** / **`0.0335`** / `0.759` |

- **Guadagno da multi-seed (3 seed, stessa architettura)**: riduce sistematicamente l'errore su tutti gli split rispetto al singolo modello (`~0.006–0.029` su MASE); il beneficio è massimo sul `transformer` (`ood_s` `0.771 → 0.742`, `id` `0.760 → 0.734`), più soggetto a varianza stocastica tra seed.
- **Guadagno da diversità architetturale (a parità di 3 modelli)**: `ens_multiarch_seed42+cqr` supera **tutti** gli ensemble mono-architettura a 3 seed sui tre split di valutazione (`id` MASE `0.733` vs `0.734–0.747`, `ood_s` `0.735` vs `0.742–0.745`, `ood_t` `0.763` vs `0.770–0.772` e CRPS migliore ovunque in test), dimostrando che combinare `MLP + GRU + Transformer` porta errori più decorrelati.
- **Effetto congiunto (`ensemble_3seeds+cqr`, 9 modelli)**: sommare i due effetti produce il miglior risultato assoluto su `MASE` e `CRPS` su tutti e quattro gli split (`MASE 0.687 / 0.728 / 0.729 / 0.758`).

---

## 5. Sintesi delle scelte confermate

| Componente | Evidenza dalle ablazioni | Scelta in `config.yaml` |
|---|---|---|
| **Meteo futuro (`use_future_meteo`)** | Contributo più forte dell'intera pipeline (`-0.058` MASE `id`, `-0.051` `ood_t`) nonostante il rumore sintetico | **Mantenuto** (`true`) |
| **Feature di dominio + trend** | Miglioramento netto su `val`, `id` (`-0.044` MASE) e `ood_t` (`-0.041` MASE) | **Mantenute** (`10` feature + trend) |
| **Rimozione vento (`drop_features: [wind]`)** | Includere `wind` peggiora leggermente MASE/CRPS su tutti gli split | **Escluso** (`F = 30`) |
| **Codifica temporale continua (`Δt`)** | Terzo contributo più grande: migliora tutte le metriche su tutti e 4 gli split (`-0.019` MASE `id`, `-0.011` `ood_s`, `-0.024` `ood_t`, `+1.9/+3.1` pp Cov80) | **Mantenuta** (`true`) |
| **Predizione residuale (`residual`)** | Riduce l'errore in estrapolazione temporale `ood_t` e migliora Cov80 | **Mantenuta** (`true`) |
| **Coupling `NDVI–GNDVI`** | `coupling_weight: 0.1` peggiora tutti gli split rispetto a `0.0` | **Disattivato** (`0.0`) |
| **Gating GLU nel Transformer** | Convergenza più rapida (`11` vs `17` epoche) e `+4/5` pp su Copertura 80% | **Mantenuto** (`true`) |
| **CQR + Ensemble 3 seed** | Migliori risultati assoluti su tutti e 4 gli split (`MASE 0.687–0.758`) | **Attivo** in valutazione |

---

## 6. Comandi riproducibili

```bash
# 1. Addestramento delle 6 ablazioni su residual_mlp (seed 42)
python main.py train --config configs/ablations_crop60/abl_mlp_no_future_meteo.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_no_domain_no_trends.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_no_delta_t.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_with_wind.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_no_residual.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_coupling_01.yaml

# 2. Addestramento ablazione Transformer senza gating GLU (seed 42)
python main.py train --config configs/ablations_crop60/abl_transformer_no_gating.yaml

# 3. Valutazione comparativa unificata in runs/eval_summary_ablations/
python main.py eval \
  runs/residual_mlp_seed42/best.pt \
  runs/abl_mlp_no_future_meteo/best.pt \
  runs/abl_mlp_no_domain_no_trends/best.pt \
  runs/abl_mlp_no_delta_t/best.pt \
  runs/abl_mlp_with_wind/best.pt \
  runs/abl_mlp_no_residual/best.pt \
  runs/abl_mlp_coupling_01/best.pt \
  runs/transformer_seed42/best.pt \
  runs/abl_transformer_no_gating/best.pt \
  --splits val id ood_s ood_t --no-plots --summary-dir runs/eval_summary_ablations

# 4. Scomposizione Ensemble: multi-seed mono-architettura vs multi-architettura
python main.py eval runs/residual_mlp_seed42/best.pt runs/residual_mlp_seed43/best.pt runs/residual_mlp_seed44/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --ensemble --ensemble-name ens_mlp_3seeds --no-plots \
  --summary-dir runs/eval_summary_ensemble_ablation/mlp_3seeds

python main.py eval runs/gru_encdec_seed42/best.pt runs/gru_encdec_seed43/best.pt runs/gru_encdec_seed44/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --ensemble --ensemble-name ens_gru_3seeds --no-plots \
  --summary-dir runs/eval_summary_ensemble_ablation/gru_3seeds

python main.py eval runs/transformer_seed42/best.pt runs/transformer_seed43/best.pt runs/transformer_seed44/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --ensemble --ensemble-name ens_transformer_3seeds --no-plots \
  --summary-dir runs/eval_summary_ensemble_ablation/transformer_3seeds

python main.py eval runs/residual_mlp_seed42/best.pt runs/gru_encdec_seed42/best.pt runs/transformer_seed42/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --ensemble --ensemble-name ens_multiarch_seed42 --no-plots \
  --summary-dir runs/eval_summary_ensemble_ablation/multiarch_seed42
```
