# Audit Fisico delle Covariate Meteo (Weather QC)

Analisi di coerenza fisica sulle covariate meteorologiche E-OBS e sul rumore additivo delle covariate future, eseguita **esclusivamente sullo split `train`** (`DATA/train_multi_output_clear_sky`, **zero *test-set peeking***) tramite [`src/weather_qc.py`](../src/weather_qc.py).

---

## 1. Perimetro e regole fisiche controllate

Il controllo verifica:

1. **Covariate storiche (`history`)** — implementato in `apply_history_weather_qc` ([`src/preprocessing.py`](../src/preprocessing.py)):
   - `wind < 0`, `solar_irradiance < 0`, `rainfall < 0`;
   - `humidity < 0` oppure `humidity > 100`;
   - `pressure <= 0`;
   - **inversioni termiche** oltre la tolleranza $\tau = 1.0\,^\circ\text{C}$ nella terna $(T_{\min}, T_{\text{avg}}, T_{\max})$:
     $$T_{\min} > T_{\text{avg}} + \tau \quad \lor \quad T_{\text{avg}} > T_{\max} + \tau \quad \lor \quad T_{\min} > T_{\max} + \tau$$
     Con `weather_temp_policy: mask_triplet` tutti i membri osservati della terna nella riga anomala vengono marcati come mancanti (`mask = True`, `NaN`) **prima** del calcolo delle feature derivate (`vpd`, `gdd`, `heat_stress`, `diurnal_temp_range`), così l'invalidazione si propaga senza alcuna interpolazione.
2. **Covariate future (`future`)** — implementato in `apply_future_weather_clip` ([`src/preprocessing.py`](../src/preprocessing.py)):
   - clipping opzionale delle sole variabili con unità fisiche note e vincolo di segno/intervallo (`wind >= 0`, `solar_irradiance >= 0`, `rainfall >= 0`, `humidity in [0, 100]`), mantenendo invariate le maschere di disponibilità;
   - `pressure`, temperature e colonne delle nubi (`thick_clouds`, `thin_clouds`, `clouds_shadows`) restano **escluse** dal clipping (le colonne delle nubi hanno scala aggregata non standardizzata e presentano valori oltre `100`).

---

## 2. Risultati dell'audit su `train` (`crop >= 60%` e 84 aree)

Output salvati in [`docs/figures/weather_qc/`](figures/weather_qc/): [`weather_qc_train_crop60.csv`](figures/weather_qc/weather_qc_train_crop60.csv), [`weather_qc_train_all84.csv`](figures/weather_qc/weather_qc_train_all84.csv) e [`weather_qc_summary.json`](figures/weather_qc/weather_qc_summary.json).

### 2.1 Riepilogo quantitativo

| Controllo | `train` ufficiale (`31` aree `crop >= 60%`) | `train` completo (`84` aree) |
|---|---:|---:|
| Finestre / timestep `history` / timestep `future` | `55.298` / `767.193` / `1.081.725` | `104.699` / `1.455.984` / `2.060.690` |
| **Anomalie scalari in `history`** (`wind<0`, `hum<0/>100`, `irr<0`, `rain<0`, `press<=0`) | **0** | **0** |
| `wind == 0.0` in `history` *(già trattato via `drop_features: [wind]`)* | `413.695` (`53.9%` degli step) | `760.772` (`52.3%` degli step) |
| **Inversioni termiche in `history` (`> 0 °C` / `> 1.0 °C`)** | `342` / **`55`** *(su 5 aree, 17 coppie area-data)* | `764` / **`284`** *(su 15 aree)* |
| **Valori scalari invalidati (`mask_triplet`, `> 1.0 °C`)** | **`165`** | **`852`** |
| `future` `rainfall < 0` (da rumore additivo) | `428.078` (`39.6%` degli step) | `795.062` (`38.6%` degli step) |
| `future` `wind < 0` (da rumore additivo) | `293.126` (`27.1%` degli step) | `539.742` (`26.2%` degli step) |
| `future` `solar_irradiance < 0` | `765` | `1.100` |
| `future` `humidity < 0` / `> 100` | `1` / `264` | `1` / `610` |
| `future` `pressure <= 0` | `0` | `0` |
| `future` inversioni termiche `> 1.0 °C` (`> 0 °C`) | `686` (`4.341`) | `1.940` (`8.529`) |
| `future` `clouds < 0` / `> 100` *(non clippati)* | `1.545.551` (`47.6%` delle celle) / `63` | `2.956.957` (`47.8%` delle celle) / `79` |

### 2.2 Evidenze principali dell'audit

- **Nessun valore fuori dominio scalare in `history`**: escludendo il caso noto `wind == 0.0` (stazioni E-OBS mancanti codificate con `0.0`), in `history` non compaiono mai pressioni non positive, piogge/irraggiamenti negativi né umidità fuori `[0, 100]`.
- **Inversioni termiche concentrate in poche aree**: sulle 84 aree complessive la maggior parte delle `284` inversioni `> 1.0 °C` proviene da `33VUF` (`192` righe), che **non fa parte** delle 31 aree ufficiali `crop >= 60%`. Sulle 31 aree effettive restano **`55` righe (`165` valori su `5` aree)**:
  - `34SEJ` (`39` righe, es. `2020-04-20`: $T_{\min}=10\,^\circ\text{C}$, $T_{\text{avg}}=15\,^\circ\text{C}$, $T_{\max}=13\,^\circ\text{C}$),
  - `30UXD` (`10` righe, es. `2018-07-27`: $T_{\min}=16\,^\circ\text{C}$, $T_{\text{avg}}=23\,^\circ\text{C}$, $T_{\max}=21\,^\circ\text{C}$),
  - `34TDP` (`3` righe, es. `2018-04-26`: $T_{\min}=12\,^\circ\text{C}$, $T_{\text{avg}}=4\,^\circ\text{C}$, $T_{\max}=26\,^\circ\text{C}$),
  - `34TDQ` (`2` righe, es. `2018-04-26`: $T_{\min}=13\,^\circ\text{C}$, $T_{\text{avg}}=10\,^\circ\text{C}$, $T_{\max}=28\,^\circ\text{C}$),
  - `29SND` (`1` riga, `2018-04-12`: $T_{\min}=11\,^\circ\text{C}$, $T_{\text{avg}}=9\,^\circ\text{C}$, $T_{\max}=16\,^\circ\text{C}$).
- **Effetto del rumore additivo in `future`**: quasi il 40% dei giorni futuri ha `rainfall < 0` perché il rumore sintetico gaussiano a media zero viene sommato a giornate asciutte con pioggia uguale a `0.0`.

---

## 3. Ablazioni controllate su `residual_mlp` (`seed: 42`, `F = 27`)

Per misurare l'impatto pratico senza introdurre bias di selezione sui test, confrontiamo sul riferimento [`residual_mlp_seed42`](../config.yaml) (`F = 27`, `drop_features: [wind]`, `clean_history_weather: true`, `clip_future_weather: false`, `sample_weight_by: area / 0.5`) le due varianti in `configs/ablations_crop60/` valutate in `runs/eval_summary_ablations/summary.md` con [`src/metrics.py`](../src/metrics.py) (sia pre-CQR sia `+cqr`):

- `abl_mlp_no_weather_qc` ([`abl_mlp_no_weather_qc.yaml`](../configs/ablations_crop60/abl_mlp_no_weather_qc.yaml)): `clean_history_weather: false`, `clip_future_weather: false`.
- `residual_mlp_seed42` *(default `config.yaml`)*: `clean_history_weather: true`, `clip_future_weather: false`.
- `abl_mlp_weather_qc_clip` ([`abl_mlp_weather_qc_clip.yaml`](../configs/ablations_crop60/abl_mlp_weather_qc_clip.yaml)): `clean_history_weather: true`, `clip_future_weather: true`.

| Esperimento | Split | RMSE | MAE | WMAPE | MASE | Pinball (`+cqr`) | CRPS (`+cqr` / pre) | Cov80 (`pre → +cqr`) |
|---|---|---|---|---|---|---|---|---|
| `abl_mlp_no_weather_qc` | `val` | **0.0665** | **0.0398** | 0.0976 | 0.705 | **0.0132** | 0.0238 / **0.0239** | 0.736 → 0.800 |
| `residual_mlp_seed42` *(default)* | `val` | **0.0665** | **0.0398** | **0.0975** | **0.704** | **0.0132** | **0.0237** / **0.0239** | 0.733 → 0.800 |
| `abl_mlp_weather_qc_clip` | `val` | 0.0669 | 0.0399 | 0.0977 | 0.705 | **0.0132** | 0.0238 / **0.0239** | 0.754 → 0.800 |
| `abl_mlp_no_weather_qc` | `id` | 0.0868 | 0.0533 | 0.1225 | 0.768 | 0.0178 | 0.0320 / 0.0321 | 0.733 → 0.778 |
| `residual_mlp_seed42` *(default)* | `id` | 0.0868 | 0.0533 | 0.1224 | 0.768 | 0.0178 | 0.0320 / 0.0321 | 0.734 → 0.780 |
| `abl_mlp_weather_qc_clip` | `id` | **0.0864** | **0.0529** | **0.1215** | **0.762** | **0.0177** | **0.0318** / **0.0318** | 0.751 → **0.786** |
| `abl_mlp_no_weather_qc` | `ood_s` | **0.1125** | **0.0691** | **0.1529** | **0.750** | **0.0231** | **0.0416** / **0.0418** | 0.711 → 0.753 |
| `residual_mlp_seed42` *(default)* | `ood_s` | 0.1166 | 0.0715 | 0.1580 | 0.776 | 0.0240 | 0.0431 / 0.0433 | 0.706 → 0.748 |
| `abl_mlp_weather_qc_clip` | `ood_s` | 0.1134 | 0.0699 | 0.1545 | 0.759 | 0.0234 | 0.0420 / 0.0422 | 0.727 → **0.757** |
| `abl_mlp_no_weather_qc` | `ood_t` | 0.0966 | 0.0589 | 0.1357 | 0.807 | 0.0199 | 0.0357 / 0.0360 | 0.685 → 0.736 |
| `residual_mlp_seed42` *(default)* | `ood_t` | 0.0965 | 0.0588 | 0.1356 | 0.806 | 0.0199 | 0.0357 / 0.0359 | 0.685 → 0.737 |
| `abl_mlp_weather_qc_clip` | `ood_t` | **0.0948** | **0.0578** | **0.1333** | **0.792** | **0.0196** | **0.0350** / **0.0352** | 0.713 → **0.748** |

**Interpretazione:**

- **Impatto su `val`, `id` e `ood_t` sostanzialmente neutro (`clean_history_weather`)**: le `55` inversioni termiche storiche rappresentano appena lo `0.007%` dei timestep di `history` sulle 31 aree (`val` `MASE 0.704` vs `0.705`, `CRPS 0.0237` vs `0.0238`; `id` `0.768` identico; `ood_t` `0.806` vs `0.807`). Lo scarto osservato su `ood_s` (`0.776` vs `0.750`), pur a parità di `seed 42`, riflette la sensibilità della traiettoria di ottimizzazione (AdamW + epoca di early stopping) di una singola rete neurale a piccole perturbazioni in input, con ampiezza pari allo spread tra seed dello stesso modello (`seed 42 → 44`: `0.776 → 0.751`, media 3 seed `0.761 ± 0.014`, [`bootstrap_ci.md`](bootstrap_ci.md)).
- **Perché `clip_future_weather` resta disattivato di default**: su `val` lascia invariata la qualità (`0.705`, `CRPS 0.0238` vs `0.704`, `0.0237`), ma azzerare `rainfall < 0` quando il rumore sintetico è centrato su `0.0` introduce un bias positivo sistematico sulle giornate asciutte (`39.6%` di giorni futuri alterati), violando l'assenza di distorsione delle covariate future senza giustificazione su `val`.
- **Scelta in [`config.yaml`](../config.yaml)**: `clean_history_weather: true` resta attivo (`weather_temp_tolerance: 1.0`, `weather_temp_policy: mask_triplet`) per coerenza fisica sulle temperature storiche E-OBS e sulle feature biofisiche derivate, mentre `clip_future_weather: false` resta spento.

---

## 4. Comandi riproducibili

```bash
# Audit fisico completo sul solo train (31 aree crop >= 60% e 84 totali)
python -m src.weather_qc

# Addestramento e valutazione delle ablazioni Weather QC (seed 42, config F=27 attuale)
python main.py train --config configs/ablations_crop60/abl_mlp_no_weather_qc.yaml
python main.py train --config configs/ablations_crop60/abl_mlp_weather_qc_clip.yaml
python main.py eval \
  runs/residual_mlp_seed42/best.pt \
  runs/abl_mlp_no_weather_qc/best.pt \
  runs/abl_mlp_weather_qc_clip/best.pt \
  --splits val id ood_s ood_t --calibrate-cqr --no-plots --summary-dir runs/eval_summary_ablations
```
