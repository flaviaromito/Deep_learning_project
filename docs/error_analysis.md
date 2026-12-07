# Analisi degli errori dell’ensemble finale

L’ensemble `ensemble_3seeds+cqr` combina nove modelli. L’analisi usa le predizioni di `runs.zip` sui tre split di test e confronta gli intervalli prima e dopo CQR, calibrata sulla validazione interna. Il MAE misura l’errore della mediana sulla scala originale. Il bias è la mediana prevista meno il valore osservato. I conteggi per indice rappresentano coppie finestra–acquisizione con target valido.

## Accuratezza e copertura per split

| Split | MAE NDVI | MAE GNDVI | MAE EVI | MASE media | Copertura media q10–q90 prima → dopo CQR |
|---|---:|---:|---:|---:|---:|
| `id` | 0,0555 | 0,0437 | 0,0522 | 0,728 | 76,0% → 78,3% |
| `ood_s` | 0,0710 | 0,0571 | 0,0734 | 0,729 | 73,4% → 75,4% |
| `ood_t` | 0,0598 | 0,0484 | 0,0578 | 0,758 | 73,7% → 75,9% |

Il GNDVI ha il MAE più basso su tutti gli split. Nelle regioni inedite (`ood_s`), l’EVI ha il MAE più alto (0,0734) e il GNDVI la copertura più bassa (74,1%). L’errore assoluto è maggiore su `ood_s` per tutti gli indici. La MASE, relativa alla persistenza, è invece più alta su `ood_t`. La copertura media su `val`, dove si stima CQR, è 80,3%.

## Giorni effettivi di anticipo

Su `ood_s`, tra 1–7 giorni e 29 giorni o più, il MAE del NDVI passa da 0,0500 a 0,1106 e la copertura dal 77,1% al 71,8%. L’errore cresce anche a parità di passo. Alla terza acquisizione passa da 0,0644 nella fascia 15–21 giorni (13.402 target, copertura 80,1%) a 0,1106 nella fascia 29+ (8.333 target, copertura 72,7%). Su `ood_t`, alla terza acquisizione, la copertura scende dall’80,7% al 70,7% nelle stesse fasce. Le fasce confrontano gruppi osservati che possono differire anche per stagione e area. [Grafico per orizzonte](../runs/error_analysis_final/cqr/errore_per_orizzonte.png)

## Stato iniziale e cali osservati

Su `ood_s` il MAE del NDVI va da 0,0598 quando l’ultima osservazione è sotto 0,30 a 0,0805 quando è almeno 0,72. Le quattro fasce riprendono le soglie della Domain EDA sul train. [Domain EDA](domain_eda.md)

I cali del NDVI superiori a 0,20 rispetto all’ultima osservazione sono diagnosticati a posteriori. In `ood_s` sono il 5,7% dei target NDVI (4.398 su 76.728) e contribuiscono al 18,4% della somma degli errori assoluti NDVI. In questi casi il bias è +0,2223 e il valore osservato cade sotto q10 nel 59,6% dei casi. In `ood_t` questo accade nel 66,7% di 769 target con un calo di questa entità. I risultati quantificano quanto il modello attenua i cali osservati. [Grafico per regime e cali](../runs/error_analysis_final/cqr/errori_ndvi.png)

## Stagione

Le stagioni sono assegnate usando la data di fine storico $t_0$. L’inverno di `ood_s` ha il MAE stagionale più alto e la copertura più bassa per tutti e tre gli indici. Per il NDVI, il MAE è 0,1056 e la copertura 66,1% su 4.572 target. Nell’estate 2022 di `ood_t`, tutti e tre gli indici hanno MAE inferiore e copertura superiore all’estate 2021. Per il NDVI, il MAE scende da 0,0497 a 0,0432 e la copertura sale dal 79,7% all’82,5% (4.236 e 4.527 target). Il confronto è descrittivo e include finestre con diversi orizzonti effettivi. [CSV con i conteggi e le metriche](../runs/error_analysis_final/cqr/metriche_per_gruppo.csv)

## Riproduzione

Eseguire i comandi dalla radice del progetto, indicando la cartella che contiene le predizioni dell’ensemble estratte da `runs.zip`.

```bash
python -m src.error_analysis runs/error_analysis_final/ensemble_3seeds --output-dir runs/error_analysis_final/cqr
python -m src.error_analysis runs/error_analysis_final/ensemble_3seeds --raw --output-dir runs/error_analysis_final/raw
```
