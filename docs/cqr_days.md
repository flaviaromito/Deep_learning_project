# CQR condizionato sui giorni effettivi

Nelle serie *clear-sky* i giorni effettivi da $t_0$ variano fortemente anche a parità di passo ($h = 1, 2, 3$): una CQR con un solo offset per passo e indice lascia gli intervalli troppo stretti quando l’acquisizione cade molti giorni dopo $t_0$ (vedi [error_analysis.md](error_analysis.md)). Questo studio confronta, sulle stesse predizioni grezze dell’ensemble finale 5-fold `ensemble_4arch_kfold5_weighted` (`runs/kfold_5/ensemble_4arch_kfold5_weighted`, 20 modelli), diverse strategie di calibrazione conformale stimate esclusivamente sulle `55.298` finestre Out-Of-Fold (`oof`, 31 aree `crop >= 60%`).

| Metodo | Offset stimati su `oof` |
|---|---|
| `grezzo` | Nessuno |
| `per_passo` | Uno per passo e indice, non negativo (CQR ufficiale nel bundle finale `checkpoints/ensemble_4arch/`) |
| `per_fascia` | Uno per fascia di giorni (1–7, 8–14, 15–21, 22–28, 29+) e indice, unendo i passi; può restringere l’intervallo |
| `per_fascia_min0` | Come `per_fascia`, ma con offset non negativi (`--cqr-by-days`, variante esplorativa) |
| `scalato_gγ` | Uno per indice, moltiplicato per `(giorni / 10)^γ`, con `γ = 0,5`, `1,0` e `γ` stimato su `oof` (`0,44`) |

L’interval score (Winkler) somma l’ampiezza dell’intervallo e una penalità $2/\alpha = 10$ volte la distanza delle osservazioni che cadono fuori. Più basso è migliore. Le metriche sono medie sui tre indici. La mediana non cambia, quindi MAE e MASE restano identici.

## Copertura q10–q90 per fascia di giorni

| Split | Metodo | Tutti | 1–7 | 8–14 | 15–21 | 22–28 | 29+ | 36+ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `oof` | `per_passo` | 80,0% | 80,6% | 80,0% | 80,2% | 78,5% | 76,6% | 74,9% |
| `oof` | `per_fascia_min0` | 80,0% | 80,1% | 80,0% | 80,0% | 80,0% | 80,0% | 77,2% |
| `id` | `per_passo` | 78,3% | 79,8% | 79,3% | 78,4% | 74,8% | 75,2% | 72,4% |
| `id` | `per_fascia_min0` | 78,6% | 79,3% | 79,3% | 78,4% | 76,1% | 78,0% | 75,0% |
| `ood_s` | `per_passo` | 75,3% | 76,9% | 76,6% | 75,3% | 74,1% | 72,3% | 70,4% |
| `ood_s` | `per_fascia_min0` | 75,8% | 76,5% | 76,8% | 75,4% | 75,6% | 74,8% | 72,8% |
| `ood_t` | `per_passo` | 76,2% | 77,4% | 78,0% | 76,3% | 73,8% | 70,7% | 67,7% |
| `ood_t` | `per_fascia_min0` | 76,5% | 77,0% | 78,1% | 76,3% | 75,3% | 73,2% | 70,0% |

Nella fascia `29+` la copertura sale di `+2,8` punti su `id` (`75,2% → 78,0%`), `+2,5` su `ood_s` (`72,3% → 74,8%`) e `+2,5` su `ood_t` (`70,7% → 73,2%`). Sul NDVI di `ood_s` passa da `73,2%` a `75,7%` (`71,5% → 74,1%` oltre i 35 giorni). Le fasce brevi (`1–21` giorni) restano sostanzialmente invariate.

## Interval score, CRPS e ampiezza

| Split | Metodo | Interval score | CRPS | Ampiezza media |
|---|---|---:|---:|---:|
| `oof` | `per_passo` | 0,1948 | 0,02348 | 0,1165 |
| `oof` | `per_fascia_min0` | **0,1947** | **0,02348** | 0,1169 |
| `id` | `per_passo` | 0,2462 | 0,02962 | 0,1401 |
| `id` | `per_fascia_min0` | **0,2457** | **0,02960** | 0,1418 |
| `ood_s` | `per_passo` | 0,3265 | 0,03917 | 0,1728 |
| `ood_s` | `per_fascia_min0` | **0,3256** | **0,03913** | 0,1755 |
| `ood_t` | `per_passo` | 0,2736 | 0,03249 | 0,1418 |
| `ood_t` | `per_fascia_min0` | **0,2728** | **0,03246** | 0,1434 |

Gli intervalli sono più larghi solo dell’`1,1–1,6%`, ma interval score e CRPS migliorano su tutti gli split di test (e anche su `oof`: `CRPS 0,023480` vs `0,023483`). La copertura aggiuntiva non deriva quindi da un allargamento indiscriminato, ma dallo spostamento dell’ampiezza verso gli orizzonti lunghi. Le differenze di CRPS sono piccole perché la calibrazione modifica solo `q10` e `q90`.

## Varianti scartate

- `per_fascia` consente offset negativi e coincide quasi ovunque con `per_fascia_min0`, ma su `1–7` giorni restringe leggermente l’intervallo (`79,2%` vs `79,3%` su `id`, `76,4%` vs `76,5%` su `ood_s`) senza migliorare interval score o CRPS.
- Lo scalamento continuo (`scalato_g0.44`, `scalato_g0.50`, `scalato_g1.00`) allarga troppo a `1–7` giorni (`80,9–81,6%` su `oof`) e meno di `per_fascia_min0` oltre i 29 giorni (`72,6–74,1%` vs `74,8%` su `ood_s`).

## Limiti

- Su `oof` ci sono `6.100` target NDVI a `29+` giorni, ma solo `942` oltre i 35. L’offset `29+` è quindi stimato soprattutto tra 29 e 35 giorni. Su `ood_s` `5.414` target superano i 35 giorni e lì la copertura resta al `72,8%` (media sui tre indici).
- La garanzia conforme vale sotto scambiabilità tra calibrazione e test. Gli split OOD la violano per costruzione, quindi la copertura nominale non è garantita.
- Il numero e i confini delle fasce sono fissati a priori, uguali a quelli dell’analisi degli errori, e non sono ottimizzati sui test.
- Il metodo `per_fascia_min0` è disponibile come opzione esplorativa (`--cqr-by-days` in `main.py eval` e `--bundle-cqr-mode by_days` in `src/kfold.py`), ma **non è attivato nel bundle finale ufficiale** (`checkpoints/ensemble_4arch/` usa la CQR standard `per_step` stimata su OOF) per mantenere rigorosamente separati i risultati ufficiali dall’analisi esplorativa degli errori.

## Riproduzione

Servono i file `predictions_<split>.npz` senza CQR generati da `python -m src.kfold --eval-only --save-preds`:

```bash
python -m src.cqr_days runs/kfold_5/ensemble_4arch_kfold5_weighted --cal-split oof --gammas 0.5 1.0 --output-dir docs/figures/cqr_days
```

Il [CSV](figures/cqr_days/cqr_per_giorni.csv) riporta, per metodo, split, indice e fascia di giorni, i conteggi, la copertura, l’ampiezza, l’interval score, il CRPS, la pinball loss e la MASE.
