# Analisi degli errori dell’ensemble finale

L’ensemble finale `ensemble_4arch_kfold5_weighted+cqr` combina venti modelli (4 architetture × 5 fold geografici sulle 31 aree `crop >= 60%`: `residual_mlp`, `gru_encdec`, `transformer`, `gbdt`), con pesi sul simplesso e calibrazione CQR standard per passo stimati esclusivamente sulle **55.298 finestre Out-Of-Fold (`oof`)**. L’analisi usa le predizioni salvate in `runs/kfold_5/ensemble_4arch_kfold5_weighted` sui tre split di test e confronta gli intervalli prima e dopo CQR. Il MAE misura l’errore della mediana sulla scala originale. Il bias è la media della mediana prevista meno il valore osservato. I conteggi per indice rappresentano coppie finestra–acquisizione con target valido. Tutti i valori sono nel [CSV con conteggi e metriche](figures/error_analysis/metriche_per_gruppo.csv).

## Accuratezza e copertura per split

| Split | Finestre | MAE NDVI | MAE GNDVI | MAE EVI | MASE media | Copertura q10–q90 (pre → post CQR) |
|---|---:|---:|---:|---:|---:|---|
| `id` | 3.336 | 0,0542 | 0,0432 | 0,0509 | 0,713 | 76,3% → 78,3% |
| `ood_s` | 25.576 | 0,0689 | 0,0561 | 0,0707 | 0,709 | 73,6% → 75,3% |
| `ood_t` | 6.511 | 0,0580 | 0,0475 | 0,0560 | 0,738 | 74,3% → 76,2% |

## L’errore cresce con i giorni effettivi, non solo col numero di passo

Le acquisizioni sono irregolari: uno stesso passo `h` può cadere dopo pochi giorni o dopo settimane. Raggruppando i target per giorni effettivi da $t_0$, il MAE cresce quasi linearmente con l’orizzonte e la copertura della CQR per passo scende sulle code lunghe.

Su `ood_s`, tra 1–7 giorni e 29 giorni o più, il MAE del NDVI passa da 0,0494 a 0,1052 e la copertura scende dal 77,4% al 73,2%. Su `id` passa da 79,7% a 75,1% (e su `ood_t` da 77,9% a 70,6%). Le fasce confrontano gruppi osservati che possono differire anche per stagione e area.

![MAE e copertura per fascia di giorni effettivi da t0](figures/error_analysis/errore_per_orizzonte.png)

La coda degli orizzonti è più lunga nei test che in `oof`: la CQR standard usa un singolo offset per `(passo, indice)` stimato su `oof`, lasciando gli intervalli leggermente troppo stretti quando uno stesso passo cade oltre i 29 giorni. La variante esplorativa condizionata sui giorni effettivi è documentata separatamente in [CQR condizionato sui giorni](cqr_days.md) (non attivata nel bundle ufficiale).

## Confronto `id` vs `ood_s` a parità di giorni

I due split hanno distribuzioni diverse degli orizzonti: i target a 29 giorni o più sono il 10,4% in `id` (1.039 su 10.008 per il NDVI) e il 15,9% in `ood_s` (12.194 su 76.728). Il confronto dentro ogni fascia separa questo effetto dalle differenze geografiche.

| Giorni da $t_0$ | MAE NDVI `id` | MAE NDVI `ood_s` | MAE pers. `id` | MAE pers. `ood_s` | MASE `id` | MASE `ood_s` | Cov80 `id` | Cov80 `ood_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–7 | 0,0380 | 0,0494 | 0,0506 | 0,0639 | 0,752 | 0,773 | 79,7% | 77,4% |
| 8–14 | 0,0454 | 0,0566 | 0,0636 | 0,0752 | 0,714 | 0,752 | 79,2% | 77,3% |
| 15–21 | 0,0564 | 0,0684 | 0,0757 | 0,0946 | 0,745 | 0,723 | 79,0% | 75,6% |
| 22–28 | 0,0743 | 0,0826 | 0,0979 | 0,1183 | 0,759 | 0,698 | 76,1% | 74,9% |
| 29+ | 0,0877 | 0,1052 | 0,1280 | 0,1531 | 0,685 | 0,687 | 75,1% | 73,2% |

A parità di giorni il MAE di `ood_s` resta più alto dell’11–30%, ma anche la persistenza peggiora in misura simile, e la MASE complessiva del NDVI è leggermente migliore su `ood_s` che su `id` (`0,723` contro `0,731`). GNDVI ed EVI mostrano un andamento simile. Le fasce non controllano stagione, clima e copertura del suolo, che differiscono tra i due split.

## Regime iniziale del NDVI, cali bruschi e stagioni

Il MAE cresce quando il NDVI iniziale a $t_0$ è più alto, cioè quando la vegetazione è vicina al picco e può cambiare più rapidamente. Nella fascia $\ge 0,72$ la copertura resta intorno al 75–81% perché anche gli intervalli previsti sono più larghi.

I cali del NDVI superiori a 0,20 rispetto all’ultima osservazione sono selezionati a posteriori, cioè usando il valore osservato. In `ood_s` sono il 5,7% dei target NDVI (4.398 su 76.728) e contribuiscono al 18,7% della somma degli errori assoluti NDVI. In questi casi il bias è +0,2208 e il valore osservato cade sotto q10 nel 62,5% dei casi. In `ood_t` questo accade nel 71,7% di 769 target con un calo di questa entità (bias +0,2225). Poiché la selezione dipende dall’esito, queste percentuali non misurano l’accuratezza complessiva del modello: confermano che i cali bruschi (sfalcio, mietitura o stress improvviso) restano solo parzialmente anticipabili dagli input.

![Errore per regime NDVI a t0, cali bruschi e stagioni](figures/error_analysis/errori_ndvi.png)

Le stagioni sono assegnate usando la data di fine storico $t_0$. L’inverno di `ood_s` ha il MAE stagionale più alto e la copertura più bassa per tutti e tre gli indici. Per il NDVI, il MAE è 0,1049 e la copertura 66,1% su 4.572 target. Nell’estate 2022 di `ood_t`, tutti e tre gli indici hanno MAE inferiore e copertura superiore all’estate 2021. Per il NDVI, il MAE scende da 0,0479 a 0,0420 e la copertura sale dal 78,7% all’81,0% (4.236 e 4.527 target). Il confronto è descrittivo e include finestre con diversi orizzonti effettivi.

## Profilo per singola area e per latitudine su `ood_s`

Su `ood_s` le 50 aree corrispondono a fasce di latitudine da 0,5° (`36.25°N`–`60.75°N`). L’ensemble batte la persistenza in **tutte e 50 le aree** (`MASE < 1,0`, mediana tra aree `0,721`, scarto interquartile `0,692–0,769`). I dati completi sono nel [CSV per area](figures/area_analysis/metriche_per_area.csv) e nel [CSV per fascia latitudinale](figures/area_analysis/metriche_per_fascia_latitudine.csv).

![Profilo per latitudine su ood_s: MAE, MASE e copertura 80%](figures/area_analysis/errore_per_latitudine_ood_s.png)

| Fascia latitudinale (`ood_s`) | Aree | Finestre (%) | MAE | MAE pers. | MASE | CRPS | Copertura 80% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `36–41,75°N` (Sud) | 12 | 4.212 (16,5%) | 0,0336 | 0,0434 | 0,773 | 0,0204 | 79,6% |
| `42–47,75°N` (Centro-Sud) | 12 | 6.636 (25,9%) | 0,0624 | 0,0866 | 0,720 | 0,0378 | 76,1% |
| `48–54,75°N` (Temperata) | 14 | 12.322 (48,2%) | 0,0723 | 0,1043 | 0,692 | 0,0431 | 74,8% |
| `55–57,75°N` (Nord) | 6 | 1.829 (7,2%) | 0,0819 | 0,1194 | 0,685 | 0,0486 | 71,7% |
| `≥58°N` (Boreale) | 6 | 577 (2,3%) | 0,1263 | 0,1582 | 0,799 | 0,0773 | 58,6% |

- **Estremo boreale (`≥58°N`, solo 2,3% delle finestre):** qui si concentra il degrado OOD residuo, con MAE `0,1263`, MASE `0,799`, CRPS `0,0773` e copertura al `58,6%`.
- **Sud mediterraneo (`36–41,75°N`):** errori assoluti più bassi di tutto il dataset (`MAE 0,0336`, copertura `79,6%`), ma MASE relativamente alta (`0,773`) perché anche la persistenza ha errore basso (`0,0434`) su cicli aridi/poco ampi.
- **Fasce temperata e nord (`48–57,75°N`, 55,4% delle finestre):** ottengono le MASE migliori (`0,692` e `0,685`), con copertura al `74,8%` e `71,7%`.

**Cinque aree peggiori e cinque migliori per MASE su `ood_s`:**

| Peggiori (lat. °N) | Finestre | MAE | MAE pers. | MASE | Cov80 | Migliori (lat. °N) | Finestre | MAE | MAE pers. | MASE | Cov80 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `60.25` | 96 | 0,0974 | 0,1090 | 0,894 | 58,1% | `50.75` | 1.072 | 0,0721 | 0,1133 | 0,635 | 77,0% |
| `37.25` | 692 | 0,0369 | 0,0429 | 0,861 | 76,5% | `49.25` | 1.037 | 0,0729 | 0,1120 | 0,651 | 73,8% |
| `59.75` | 23 | 0,1014 | 0,1211 | 0,841 | 56,0% | `53.75` | 1.008 | 0,0699 | 0,1056 | 0,661 | 76,3% |
| `58.75` | 120 | 0,1365 | 0,1664 | 0,821 | 61,1% | `55.75` | 461 | 0,0775 | 0,1165 | 0,664 | 71,1% |
| `41.25` | 343 | 0,0389 | 0,0481 | 0,813 | 78,9% | `56.75` | 427 | 0,0886 | 0,1321 | 0,669 | 70,3% |

## Limiti operativi e implicazioni

- **Calendario clear-sky noto a priori:** come da formato del dataset, i giorni effettivi delle 3 acquisizioni future sono noti in input (`target_delta_t`). In uso operativo reale richiederebbero una griglia fissa o una previsione separata della copertura nuvolosa.
- **Sotto-copertura boreale e sugli orizzonti lunghi:** oltre i 58°N (`58,6%` di copertura) e oltre i 29 giorni (`70,6%–75,1%` per NDVI) la CQR standard per passo resta conservativa; gli offset per fascia di giorni ([`cqr_days.md`](cqr_days.md)) mostrano un recupero esplorativo di `+2,5/+2,8 pp` oltre i 29 giorni.
- **Eventi antropici improvvisi:** i cali bruschi di NDVI (`< −0,20`) concentrano quasi un quinto dell’errore assoluto totale su `ood_s` (`18,7%`) perché sfalci e mietiture non sono determinabili dal solo meteo.

## Riproduzione

Servono le predizioni salvate con `python -m src.kfold --eval-only --save-preds`.

```bash
python -m src.error_analysis runs/kfold_5/ensemble_4arch_kfold5_weighted --output-dir docs/figures/error_analysis
python -m src.area_analysis runs/kfold_5/ensemble_4arch_kfold5_weighted --split ood_s --output-dir docs/figures/area_analysis
```
