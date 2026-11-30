# Domain EDA — Fisica della Clorofilla, Fenologia e Driver Agrometeorologici

> **Riproducibilità:** tutti i numeri e i grafici di questo studio sono generati su **tutti i 140.122 campioni** dei 4 split (`train`, `id`, `ood_s`, `ood_t`) con:
> ```bash
> python -m src.domain_eda
> ```
> Output generati in `runs/domain_eda/`:
> - `01_chlorophyll_spectroscopy_and_saturation.png`
> - `02_phenology_climate_and_latitude_ood.png`
> - `03_agrometeo_stress_drivers_chlorophyll.png`
> - `04_dynamics_asymmetry_and_quantiles.png`
> - `05_ood_temporal_2022_drought_and_anomalies.png`
> - `domain_eda_summary.json`

---

## 1. Spettroscopia della Clorofilla: perché NDVI, GNDVI ed EVI si comportano diversamente

I tre target sono misurati su pixel di colture agricole europee (*cropland*: frumento, mais e cereali) dalle bande Sentinel-2 **Blue (~490 nm)**, **Green (~560 nm)**, **Red (~665 nm)** e **NIR (~842 nm)**.

### 1.1 Ruolo fisico delle bande e ricostruzione algebrica senza bande grezze
- **Red (~665 nm):** picco di assorbimento della **clorofilla $a$ e $b$**. Già a concentrazioni medio-alte di clorofilla ($\text{LAI} > 2\text{--}3$), per la legge di Beer-Lambert la banda Red assorbe >90–95% della radiazione incidente e **va in saturazione**.
- **Green (~560 nm):** il coefficiente di assorbimento molare della clorofilla nel verde è molto inferiore rispetto al rosso; per questo il **GNDVI** (*Gitelson et al., 1996*) resta sensibile alle variazioni di **clorofilla totale fogliare (e stato azotato)** anche su chiome dense.
- **NIR (~842 nm):** i pigmenti clorofilliani sono trasparenti; l'alta riflettanza dipende dallo **scattering cellulare del mesofillo** e dalla **struttura/biomassa fogliare (LAI)**, ben tracciata da **EVI** senza saturazione.

Anche senza disporre delle singole bande nei file `.npz`, dalle definizioni di $\text{NDVI}$ e $\text{GNDVI}$ è possibile **ricostruire algebricamente** due grandezze fisiche fondamentali:
1. **Chlorophyll Index Green** (*Gitelson et al., 2003*), **linearmente proporzionale** al contenuto di clorofilla della chioma:
   $$\text{CI}_{\text{green}} = \frac{\text{NIR}}{\text{Green}} - 1 = \frac{2\,\text{GNDVI}}{1 - \text{GNDVI}}$$
2. **Rapporto visibile $\text{Green}/\text{Red}$** (indice diretto di inverdimento vs ingiallimento/suolo):
   $$\frac{\text{Green}}{\text{Red}} = \frac{1 - \text{GNDVI}}{1 + \text{GNDVI}} \cdot \frac{1 + \text{NDVI}}{1 - \text{NDVI}}$$

### 1.2 Evidenze empiriche sul dataset (`train`, $N = 104.699$)
1. **Soglia ottica di inverdimento ($\text{NDVI} = \text{GNDVI} \iff \text{Green}/\text{Red} = 1$):**
   - Complessivamente nel `train`, $\text{GNDVI} > \text{NDVI}$ nel **70.7%** dei campioni (spiegando perché la media di GNDVI è `0.496` contro `0.446` di NDVI).
   - Sotto $\text{NDVI} < 0.40$ (suolo arato, stoppie post-raccolto, grano maturo giallo-bruno dove la riflettanza $\text{Red} > \text{Green}$), **$\text{GNDVI} > \text{NDVI}$ nel 98.1% dei casi** ($\text{Green}/\text{Red}$ mediano scende fino a `~0.73`).
   - Il **crossover ottico** avviene a **$\text{NDVI} \approx 0.565$**.
   - Sopra $\text{NDVI} > 0.65$ (chioma clorofilliana attiva, in cui il forte assorbimento della clorofilla abbatte $\text{Red}$ sotto $\text{Green}$), **$\text{NDVI} > \text{GNDVI}$ nel 97.7% dei casi**, con $\text{Green}/\text{Red}$ che sale fino a `~1.90`.
2. **Verifica quantitativa della saturazione di Beer-Lambert:**
   - Confrontando la pendenza rispetto a $\text{EVI}$ (proxy strutturale non saturo) tra chioma media ($\text{EVI} \in [0.20, 0.45)$) e chioma densa ($\text{EVI} \in [0.50, 0.85]$):
     - la sensibilità di **NDVI crolla del −55.7%** (pendenza da `1.142` a `0.506`);
     - anche la forma normalizzata di **GNDVI** si comprime (da `0.666` a `0.299`);
     - al contrario, **$\text{CI}_{\text{green}}$ non satura affatto** (pendenza da `5.73` a `6.37`, **+11.0%**).
3. **Disaccoppiamento Clorofilla vs Struttura:** la correlazione più bassa tra i tre target nel `train` è proprio **GNDVI–EVI (`0.797`)** contro NDVI–GNDVI (`0.949`): durante stress caldo/secco o maturazione la pianta degrada prima i pigmenti clorofilliani (calo GNDVI) e solo successivamente perde struttura fogliare (EVI).

---

## 2. Fenologia delle Colture Europee e Generalizzazione Spaziale (`ood_s`)

### 2.1 Inversione stagionale Nord–Sud nel `train`
Stratificando il ciclo annuale della clorofilla (`GNDVI`) per classe climatica di Köppen:

| Clima | Campioni `train` | Regime colturale prevalente | Picco Clorofilla | Media Apr–Mag | Media Lug–Ago |
|---|---:|---|---:|---:|---:|
| **`Csa`** (Mediterraneo caldo) | 36.875 (35.2%) | Cereali autunno-vernini (grano duro/tenero) | **Marzo** (`0.554`) | `0.510` | `0.450` *(post-mietitura)* |
| **`BSk`** (Semi-arido freddo, es. Meseta) | 23.030 (22.0%) | Cereali vernini in asciutta | **Marzo** (`0.507`) | `0.487` | `0.438` *(post-mietitura)* |
| **`Cfb`** (Temperato oceanico) | 17.696 (16.9%) | Cereali vernini tardivi + colture primaverili | **Maggio** (`0.622`) | `0.611` | `0.491` |
| **`Dfb`** (Continentale umido) | 18.425 (17.6%) | Ripresa post-disgelo + mais/cereali estivi | **Giugno** (`0.592`) | `0.553` | `0.531` |
| **`Cfa`** (Subtropicale umido, es. Pianura Padana) | 2.004 (1.9%) | Colture estive irrigue (mais) | **Luglio** (`0.611`) | `0.557` | `0.604` |
| **`Dfc`** (Boreale / Subartico) | 1.926 (1.8%) | Stagione vegetativa breve estiva | **Giugno** (`0.663`) | `0.599` | `0.618` |

**Implicazione critica per i modelli:** nei mesi di **Marzo–Maggio** la variazione futura $\Delta\text{GNDVI}_{\text{step3}}$ ha **segno opposto** a parità di `day_of_year`:
- in **`Csa`** è già **negativa** (`-0.013` a marzo, `-0.030` ad aprile, `-0.032` a maggio: ingiallimento/maturazione del grano);
- in **`Dfb`** è **fortemente positiva** (`+0.080` a marzo, `+0.046` ad aprile, `+0.018` a maggio: pieno *green-up* primaverile).
Viceversa, tra **Ottobre e Dicembre** `Csa` mostra *green-up* positivo (`+0.018` … `+0.037`, emergenza dei seminativi autunnali dopo le piogge), mentre `Dfb` scende (`-0.029` … `-0.035`, dormienza invernale).

### 2.2 Perché `ood_s` è difficile (e come risolverlo col dominio)
Nello split `ood_s` (`climate == "unknown"` nel 100% dei 25.576 campioni), i nomi delle aree riportano la **latitudine geografica esatta** (`36.25°N` … `60.75°N`), mappabile sulle stesse 4 fasce MGRS (`S`, `T`, `U`, `V`):

| Fascia latitudinale in `ood_s` | Campioni `ood_s` (%) | Picco GNDVI | $T_{\text{avg}}$ media | Orizzonte mediano Step 3 (p95) |
|---|---:|---:|---:|---:|
| **32–40°N (Sud / Mediterraneo)** | 3.053 (**11.9%**) | Marzo (`0.486`) | `20.5 °C` | **15 gg** (`35 gg`) |
| **40–48°N (Sud-Centro Europa)** | 7.795 (**30.5%**) | Maggio (`0.570`) | `16.8 °C` | **20 gg** (`50 gg`) |
| **48–56°N (Centro-Nord Europa)** | 13.088 (**51.2%**) | Giugno (`0.602`) | `14.9 °C` | **25 gg** (`55 gg`) |
| **56–64°N (Nord / Boreale)** | 1.640 (**6.4%**) | Giugno (`0.632`) | `12.3 °C` | **25 gg** (`65 gg`) |

> **Shift strutturale scoperto:** mentre il `train` è dominato al **57.2%** da climi mediterranei/semi-aridi (`Csa + BSk`), **`ood_s` è composto al 57.6% da latitudini centro-settentrionali e boreali (`48°–61°N`)**, con nuvolosità più persistente che allunga l'orizzonte mediano di Step 3 da 15 a 25 giorni. Un modello che memorizza la stagionalità media di `day_of_year` sul `train` sbaglia sistematicamente fase fenologica su `ood_s`; al contrario, condizionare la previsione sul **regime termico/evaporativo reale (`GDD`, `VPD`, `T_avg`, `solar_irradiance`)** disambigua fisicamente Nord e Sud Europa senza bisogno dell'etichetta `climate`.

---

## 3. Driver Agrometeorologici della Clorofilla (VPD, Ottimo Termico, Heat Stress)

Sulle **colture vegetativamente attive** ($\text{NDVI}_{t_0} \ge 0.35$, $N = 70.144$ nel `train`), l'analisi conferma i meccanismi fisiologici di regolazione stomatica e foto-ossidazione della clorofilla:

1. **Il VPD (*Vapor Pressure Deficit*, formula di Tetens) è il miglior predittore meteo singolo della variazione di clorofilla:**
   - Correlazione di Spearman con $\Delta\text{GNDVI}_{\text{step3}}$ / $\Delta\text{NDVI}_{\text{step3}}$:
     - **`VPD` a $T_{\max}$ (derivata):** $\rho = -0.288$ ($\Delta\text{GNDVI}$), $\rho = -0.331$ ($\Delta\text{NDVI}$);
     - **`VPD` medio (derivata):** $\rho = -0.282$ ($\Delta\text{GNDVI}$), $\rho = -0.323$ ($\Delta\text{NDVI}$);
     - batte nettamente ogni singola variabile meteo grezza presa separatamente: `max_temperature` ($\rho = -0.248$), `solar_irradiance` ($\rho = -0.230$), `humidity` ($\rho = +0.226$), `avg_temperature` ($\rho = -0.223$), `rainfall` ($\rho = +0.140$).
   - **Meccanismo biologico:** ad alto VPD e scarsa pioggia cumulata la pianta chiude gli stomi; la radiazione solare non smaltita dal ciclo di Calvin genera specie reattive dell'ossigeno (ROS) che degradano rapidamente la clorofilla ($\Delta\text{GNDVI}_{\text{step3}} = -0.0178$, $\Delta\text{NDVI}_{\text{step3}} = -0.0353$ per $\text{VPD} \ge 1.5\text{ kPa}$ e pioggia $<10\text{ mm}$, contro mediana quasi stazionaria `-0.0003` in regime umido-mite).
2. **Risposta termica fortemente non-lineare (Ottimo fotosintetico vs Heat Stress):**
   - Sotto $T_{\max} < 8\,^\circ\text{C}$: arresto vegetativo / danni da freddo ($\Delta V < 0$);
   - **$T_{\max} \in [10, 20]\,^\circ\text{C}$**: **ottimo termico fotosintetico** (mediana positiva di crescita e quantile $q_{0.90}$ di $\Delta\text{GNDVI}$ fino a `+0.10`);
   - **$T_{\max} > 30\text{--}33\,^\circ\text{C}$ (Heat Stress)**: denaturazione progressiva del Fotosistema II e senescenza accelerata — con $T_{\max} \ge 33\,^\circ\text{C}$ ($N = 15.384$) si osserva un calo medio di **`-0.039` su GNDVI** e **`-0.062` su NDVI** (contro `+0.0002` e `+0.0065` per $T_{\max} \le 26\,^\circ\text{C}$).

---

## 4. Eteroschedasticità Asimmetrica dei Quantili e Orizzonte Reale $\Delta t$

L'analisi dei quantili empirici $(q_{0.1}, q_{0.5}, q_{0.9})$ di $\Delta V_{\text{step3}}$ spiega perché la previsione probabilistica deve dipendere fortemente dallo **stato iniziale di clorofilla** $V(t_0)$ e da **$\Delta t$**:

| Stato iniziale $\text{NDVI}_{t_0}$ | Campioni | Spread alto $(q_{0.9} - q_{0.5})$ | Spread basso $(q_{0.5} - q_{0.1})$ | Rapporto asimmetria Down / Up | Crolli netti $\Delta\text{NDVI} < -0.20$ (mietitura/stress) |
|---|---:|---:|---:|---:|---:|
| **Suolo / Emergenza (`0.10–0.30`)** | 24.435 | `0.100` | `0.035` | **`0.35×`** *(asimmetria in salita)* | `0.46%` |
| **Sviluppo intermedio (`0.30–0.55`)** | 46.516 | `0.127` | `0.103` | **`0.81×`** *(quasi simmetrico)* | `2.21%` |
| **Chioma densa (`0.55–0.72`)** | 25.226 | `0.109` | `0.158` | **`1.44×`** *(asimmetria in discesa)* | `8.26%` |
| **Picco clorofilla (`0.72–0.95`)** | 7.808 | `0.090` | `0.196` | **`2.17×`** *(forte coda bassa)* | **`15.22%`** |

- Al picco vegetativo il tetto fisico di saturazione comprime $q_{0.9} - q_{0.5}$, mentre **mietitura meccanica, sfalcio e senescenza estiva** generano una coda sinistra più che doppia rispetto alla coda destra (**15.2% di crolli verticali $>0.20$ punti di NDVI**).
- L'ampiezza dell'intervallo all'80% $(q_{0.9} - q_{0.1})$ cresce quasi linearmente con i **giorni reali $\Delta t$** (da `~0.11` a 5 giorni fino a `~0.37` per NDVI e `~0.26` per GNDVI oltre 40 giorni): `target_delta_t` è quindi indispensabile per calibrare la copertura all'80%.

---

## 5. Shift Temporale (`ood_t`: Siccità Europea 2022) e Artefatti Fisici del Sensore

### 5.1 L'estate 2022 nello split `ood_t` (stesse 80 aree di `train` e `id`)
Isolando i mesi estivi (Giugno–Agosto) sulle stesse 80 aree geografiche:
- Nel **2022** (`ood_t`), la **siccità e le ondate di calore europee** portano $T_{\max}$ media estiva a **`29.23 °C`** (contro `27.85 °C` in `id` 2020), la quota di finestre con picchi $>32\,^\circ\text{C}$ al **`72.6%`** (contro `60.1%` nel 2020) e il **VPD medio a `1.134 kPa`** (**+15.0%** di stress evaporativo rispetto a `id` 2020), deprimendo il `GNDVI` medio estivo da `0.514` (`id`) a **`0.498`** (e `NDVI` da `0.479` a **`0.446`**).

### 5.2 Scoperta chiave sulle nubi residue nei giorni "clear-sky" (`clouds_t0 > 0`)
Sebbene i target siano filtrati come *clear-sky*, nel **34.0%** delle finestre del `train` il giorno di acquisizione $t_0$ presenta comunque frazioni non nulle di `thick_clouds + thin_clouds + clouds_shadows` sul minicubo (e nel **9.73%** dei casi la somma supera il **20%**):
- Quando `clouds_t0 >= 20%`, nubi sottili (cirri) e ombre ai bordi non mascherate attenuano la riflettanza apparente a $t_0$ (`NDVI_t0` medio `0.422` vs `0.447` con cielo puro `0%`), provocando al passaggio successivo $t_1$ un **rimbalzo apparente positivo** ($\Delta\text{NDVI}_{\text{step1}} = +0.0154$, contro `-0.0092` quando `clouds_t0 == 0%`).
- Questo spiega anche il comportamento della derivata storica (`slope_gndvi`, Figura 4B): la forte *mean-reversion* ad orizzonte breve sparisce quasi del tutto quando `clouds_t0 == 0%` e si concentra nei campioni con `clouds_t0 >= 10%`. **Le 3 feature di nuvolosità non vanno mai scartate**, perché permettono al modello di distinguere un **vero calo biologico di clorofilla** da una **falsa attenuazione ottica da cirri/ombre a $t_0$**.

### 5.3 Diagnosi definitiva dell'anomalia `wind == 0`
- Nel `train`, **32 aree su 84** hanno `wind == 0.0` in **>95% dei giorni**, mentre sulle stesse 80 aree negli anni 2020 (`id`) e 2021–2022 (`ood_t`) la quota crolla all'`8–16%` (e in `ood_s` è `<4%` in tutti gli anni).
- Si tratta quindi con certezza di **stazioni anemometriche mancanti nella griglia E-OBS pre-2020 codificate con `0.0` anziché `NaN`**, non di assenza fisica di vento. Trattare `wind == 0.0` come mancante (`mask = True`) o fare ablation su `wind` evita uno shift spurio enorme tra `train` e test.

---

## 6. Sintesi delle Implicazioni Dirette per Preprocessing e Modelli

| Evidenza dal Dominio | Scelta progettuale raccomandata |
|---|---|
| Saturazione di NDVI ad alta clorofilla (−55.7% pendenza) vs linearità di $\text{CI}_{\text{green}}$ | Affiancare in feature engineering $\text{CI}_{\text{green}}$, rapporto $\text{Green}/\text{Red}$ e gap $\text{GNDVI} - \text{NDVI}$ sulle osservazioni clear-sky storiche e su `last_obs`. |
| Inversione stagionale Nord–Sud (`train` 57% Mediterraneo vs `ood_s` 58% Centro-Nord) | Non affidarsi al solo `day_of_year`: fornire esplicitamente **GDD** ($\max(0, T_{\text{avg}}-5)$), **Heat Stress** ($\max(0, T_{\max}-30)$), **VPD** (Tetens) e **somme cumulate** di pioggia/radiazione/GDD. |
| Risposta ritardata del sistema suolo–pianta–clorofilla | Usare architetture sequenziali causali (es. GRU / TCN / Transformer con $\Delta t$) che accumulano lo stato idrico-termico giorno per giorno, superando le semplici medie di `ResidualMLPBaseline`. |
| Rapporto asimmetria quantili che passa da `0.35×` a `2.17×` al crescere di $V(t_0)$ | Passare esplicitamente `last_obs` (livello assoluto di clorofilla) + `target_delta_t` dentro la testa dei quantili `MonotonicQuantileHead`, con vincolo fisico finale in $[-1, 1]$. |
| Rimbalzo apparente da cirri/ombre residue a $t_0$ (`clouds_t0 > 0` nel 34% dei casi) | Mantenere `thick_clouds`, `thin_clouds`, `clouds_shadows` e la derivata storica (`slope`) affinché la rete separi senescenza reale da rumore atmosferico su `last_obs`. |
| `wind == 0` in >95% dei giorni su 32 aree del `train` vs 4–16% in test | Mascherare `wind == 0` come missing (`True` nella maschera) oppure testare `drop_features: ["wind"]` in validazione per area. |
