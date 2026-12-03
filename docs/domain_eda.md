# Domain EDA — Fisica della Clorofilla, Fenologia e Driver Agrometeorologici

> **Protocollo metodologico (zero test-set peeking):**
> In conformità alle regole del progetto (*"Use `id`, `ood-s` and `ood-t` for evaluation only"*), questo studio separa rigorosamente due livelli:
> 1. **Scelte di Preprocessing e Feature Engineering (Sezioni 1–6):** tutte le formule derivate, le soglie fisiologiche e le decisioni progettuali sono motivate **esclusivamente** tramite letteratura biofisica/agronomica (*Gitelson et al., 1996, 2003*; *Allen et al., 1998 — FAO-56*; *Porter & Gawith, 1999*) ed evidenze empiriche calcolate sul **solo split `train` ($N = 104.699$)**. Nessuna soglia, trasformazione o statistica di normalizzazione è stata scelta o stimata guardando `id`, `ood_s` o `ood_t`.
> 2. **Diagnostica descrittiva degli split di benchmark (Appendice — Sezione 7):** la caratterizzazione degli shift latitudinali e inter-annuali negli split di test è riportata a solo scopo conoscitivo per l'*error analysis* post-valutazione, senza alcun ritorno sulle scelte di modello o preprocessing.
>
> **Riproducibilità:** script eseguibile con `python -m src.domain_eda` (output in `runs/domain_eda/`).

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

## 2. Fenologia delle Colture Europee e Inversione Stagionale nel `train`

Stratificando il ciclo annuale della clorofilla (`GNDVI`) per classe climatica di Köppen **esclusivamente sullo split `train`** ($N = 104.699$):

| Clima | Campioni `train` | Regime colturale prevalente | Picco Clorofilla | Media Apr–Mag | Media Lug–Ago |
|---|---:|---|---:|---:|---:|
| **`Csa`** (Mediterraneo caldo) | 36.875 (35.2%) | Cereali autunno-vernini (grano duro/tenero) | **Marzo** (`0.554`) | `0.510` | `0.450` *(post-mietitura)* |
| **`BSk`** (Semi-arido freddo, es. Meseta) | 23.030 (22.0%) | Cereali vernini in asciutta | **Marzo** (`0.507`) | `0.487` | `0.438` *(post-mietitura)* |
| **`Cfb`** (Temperato oceanico) | 17.696 (16.9%) | Cereali vernini tardivi + colture primaverili | **Maggio** (`0.622`) | `0.611` | `0.491` |
| **`Dfb`** (Continentale umido) | 18.425 (17.6%) | Ripresa post-disgelo + mais/cereali estivi | **Giugno** (`0.592`) | `0.553` | `0.531` |
| **`Cfa`** (Subtropicale umido, es. Pianura Padana) | 2.004 (1.9%) | Colture estive irrigue (mais) | **Luglio** (`0.611`) | `0.557` | `0.604` |
| **`Dfc`** (Boreale / Subartico) | 1.926 (1.8%) | Stagione vegetativa breve estiva | **Giugno** (`0.663`) | `0.599` | `0.618` |

**Implicazione critica (già interna al solo `train`):** nei mesi di **Marzo–Maggio** la variazione futura $\Delta\text{GNDVI}_{\text{step3}}$ ha **segno opposto** a parità di `day_of_year`:
- in **`Csa`** è già **negativa** (`-0.013` a marzo, `-0.030` ad aprile, `-0.032` a maggio: ingiallimento/maturazione del grano);
- in **`Dfb`** è **fortemente positiva** (`+0.080` a marzo, `+0.046` ad aprile, `+0.018` a maggio: pieno *green-up* primaverile).
Viceversa, tra **Ottobre e Dicembre** `Csa` mostra *green-up* positivo (`+0.018` … `+0.037`, emergenza dei seminativi autunnali dopo le piogge), mentre `Dfb` scende (`-0.029` … `-0.035`, dormienza invernale).

Poiché il `train` è sbilanciato al **57.2%** verso climi mediterranei/semi-aridi (`Csa + BSk`) e l'etichetta `climate` non può essere usata come input per generalizzare a regioni inedite, un modello che si affida al solo calendario astronomico (`day_of_year`) rischia di proiettare la fenologia mediterranea su tutta Europa. Per disambiguare fisicamente la fase fenologica senza usare coordinate o classi climatiche si introducono **tempo termico (`GDD`)** e **domanda evaporativa (`VPD`)**.

---

## 3. Driver Agrometeorologici della Clorofilla (VPD, Ottimo Termico, Heat Stress)

Sulle **colture vegetativamente attive del solo `train`** ($\text{NDVI}_{t_0} \ge 0.35$, $N = 70.144$), l'analisi conferma i meccanismi fisiologici standard della letteratura agronomica (*Allen et al., 1998 — FAO-56*; *Porter & Gawith, 1999*):

1. **Il VPD (*Vapor Pressure Deficit*, equazione di Tetens, *FAO-56*) è il miglior predittore meteo singolo della variazione di clorofilla nel `train`:**
   - Correlazione di Spearman con $\Delta\text{GNDVI}_{\text{step3}}$ / $\Delta\text{NDVI}_{\text{step3}}$ sul `train`:
     - **`VPD` a $T_{\max}$ (derivata):** $\rho = -0.288$ ($\Delta\text{GNDVI}$), $\rho = -0.331$ ($\Delta\text{NDVI}$);
     - **`VPD` medio (derivata):** $\rho = -0.282$ ($\Delta\text{GNDVI}$), $\rho = -0.323$ ($\Delta\text{NDVI}$);
     - batte nettamente ogni singola variabile meteo grezza presa separatamente: `max_temperature` ($\rho = -0.248$), `solar_irradiance` ($\rho = -0.230$), `humidity` ($\rho = +0.226$), `avg_temperature` ($\rho = -0.223$), `rainfall` ($\rho = +0.140$).
   - **Meccanismo biologico:** ad alto VPD e scarsa pioggia la pianta chiude gli stomi; la radiazione solare non smaltita dal ciclo di Calvin genera specie reattive dell'ossigeno (ROS) che degradano rapidamente la clorofilla ($\Delta\text{GNDVI}_{\text{step3}} = -0.0178$, $\Delta\text{NDVI}_{\text{step3}} = -0.0353$ nel `train` per $\text{VPD} \ge 1.5\text{ kPa}$ e pioggia $<10\text{ mm}$, contro mediana quasi stazionaria `-0.0003` in regime umido-mite).
2. **Soglie termiche fisiologiche dei cereali europei (*Porter & Gawith, 1999*) verificate sul `train`:**
   - **Soglia base di accrescimento $T_{\text{base}} = 5\,^\circ\text{C}$ (`GDD`):** soglia canonica per frumento e cereali temperati; sotto $T_{\max} < 8\,^\circ\text{C}$ nel `train` si osserva arresto vegetativo ($\Delta V < 0$);
   - **$T_{\max} \in [10, 20]\,^\circ\text{C}$**: **ottimo termico fotosintetico** (mediana positiva di crescita e quantile $q_{0.90}$ di $\Delta\text{GNDVI}$ fino a `+0.10`);
   - **Soglia critica di stress termico $T_{\text{crit}} = 30\,^\circ\text{C}$ (`Heat Stress`):** soglia canonica di inattivazione della Rubisco attivasi e danno al Fotosistema II nei cereali (*Porter & Gawith, 1999*; *Lobell et al., 2011*) — già nel solo `train`, per $T_{\max} \ge 33\,^\circ\text{C}$ ($N = 15.384$) si misura un calo medio di **`-0.039` su GNDVI** e **`-0.062` su NDVI** (contro `+0.0002` e `+0.0065` per $T_{\max} \le 26\,^\circ\text{C}$).

---

## 4. Eteroschedasticità Asimmetrica dei Quantili e Orizzonte Reale $\Delta t$ (sul `train`)

L'analisi dei quantili empirici $(q_{0.1}, q_{0.5}, q_{0.9})$ di $\Delta V_{\text{step3}}$ sul `train` spiega perché la previsione probabilistica deve dipendere dallo **stato iniziale di clorofilla** $V(t_0)$ e da **$\Delta t$**:

| Stato iniziale $\text{NDVI}_{t_0}$ (`train`) | Campioni | Spread alto $(q_{0.9} - q_{0.5})$ | Spread basso $(q_{0.5} - q_{0.1})$ | Rapporto asimmetria Down / Up | Crolli netti $\Delta\text{NDVI} < -0.20$ (mietitura/stress) |
|---|---:|---:|---:|---:|---:|
| **Suolo / Emergenza (`0.10–0.30`)** | 24.435 | `0.100` | `0.035` | **`0.35×`** *(asimmetria in salita)* | `0.46%` |
| **Sviluppo intermedio (`0.30–0.55`)** | 46.516 | `0.127` | `0.103` | **`0.81×`** *(quasi simmetrico)* | `2.21%` |
| **Chioma densa (`0.55–0.72`)** | 25.226 | `0.109` | `0.158` | **`1.44×`** *(asimmetria in discesa)* | `8.26%` |
| **Picco clorofilla (`0.72–0.95`)** | 7.808 | `0.090` | `0.196` | **`2.17×`** *(forte coda bassa)* | **`15.22%`** |

- Al picco vegetativo il tetto fisico di saturazione comprime $q_{0.9} - q_{0.5}$, mentre **mietitura meccanica, sfalcio e senescenza estiva** generano una coda sinistra più che doppia rispetto alla coda destra (**15.2% di crolli verticali $>0.20$ punti di NDVI**).
- L'ampiezza dell'intervallo all'80% $(q_{0.9} - q_{0.1})$ cresce quasi linearmente con i **giorni reali $\Delta t$** (da `~0.11` a 5 giorni fino a `~0.37` per NDVI e `~0.26` per GNDVI oltre 40 giorni nel `train`): `target_delta_t` è quindi indispensabile per calibrare la copertura all'80%.

---

## 5. Artefatti Fisici del Sensore e delle Stazioni Meteo nel `train`

### 5.1 Nubi residue nei giorni "clear-sky" (`clouds_t0 > 0` nel `train`)
Sebbene i target siano filtrati come *clear-sky*, nel **34.0%** delle finestre del `train` il giorno di acquisizione $t_0$ presenta comunque frazioni non nulle di `thick_clouds + thin_clouds + clouds_shadows` sul minicubo (e nel **9.73%** dei casi la somma supera il **20%**):
- Quando `clouds_t0 >= 20%`, nubi sottili (cirri) e ombre ai bordi non mascherate attenuano la riflettanza apparente a $t_0$ (`NDVI_t0` medio `0.422` vs `0.447` con cielo puro `0%`), provocando al passaggio successivo $t_1$ un **rimbalzo apparente positivo** ($\Delta\text{NDVI}_{\text{step1}} = +0.0154$, contro `-0.0092` quando `clouds_t0 == 0%`).
- Questo spiega anche il comportamento della derivata storica (`slope_gndvi`): la forte *mean-reversion* ad orizzonte breve sparisce quasi del tutto quando `clouds_t0 == 0%` e si concentra nei campioni con `clouds_t0 >= 10%`. **Le 3 feature di nuvolosità (e la loro somma `cloud_cover_total`) vanno mantenute**, perché permettono al modello di distinguere un **vero calo biologico di clorofilla** da una **falsa attenuazione ottica da cirri/ombre a $t_0$**.

### 5.2 Diagnosi dell'anomalia `wind == 0` dentro il `train`
- Già all'interno del solo `train`, la distribuzione spaziale del vento è nettamente bimodale: **32 aree su 84** hanno `wind == 0.0` in **>95% dei giorni**, mentre le restanti **52 aree del `train`** mostrano velocità del vento fisiologiche positive (portando la media aggregata di zeri al 52.3% sul `train`).
- Su griglie giornaliere E-OBS a scala di 2.5 km, una serie interamente identica a `0.0000 m/s` per anni interi identifica univocamente **stazioni anemometriche assenti nella griglia E-OBS pre-2020 codificate con `0.0` anziché `NaN`**, non assenza fisica di vento. Trattare `wind == 0.0` come mancante (`mask_wind_zeros: true`, `mask = True`) o valutarne la rimozione in validazione (`drop_features: ["wind"]`) corregge l'artefatto alla radice usando unicamente informazioni del `train`. *(Aggiornamento post-validazione su `val`: la validazione multi-seed ha promosso la rimozione completa `drop_features: [wind]` con `mask_wind_zeros: false` come default in `config.yaml`, anche perché il rumore sintetico in `future` porta `wind < 0.0` al `26.19%` nel `train`.)*

---

## 6. Sintesi delle Scelte Progettuali (Derivate Esclusivamente da `train` e Letteratura)

> Tutte le feature derivate sono modulari e disattivabili da `config.yaml` (`domain_features: []`, `mask_wind_zeros: false`): la loro effettiva adozione nel modello finale è subordinata ad **ablation study esclusivamente sullo split di validazione interno (`val`)** (concluso per `wind` con la promozione di `drop_features: [wind]`; restano da completare le ablation residue su `domain_features`).

| Evidenza da letteratura e solo `train` | Scelta progettuale sottoposta ad ablation su `val` |
|---|---|
| Saturazione di Beer-Lambert su NDVI nel `train` (−55.7% pendenza) vs linearità di $\text{CI}_{\text{green}}$ (*Gitelson et al., 2003*) | Affiancare $\text{CI}_{\text{green}}$ e rapporto visibile $\text{Green}/\text{Red}$ sulle osservazioni clear-sky storiche (100% mascherati in `future`). |
| Inversione stagionale interna al `train` (`Csa`/`BSk` $\Delta\text{GNDVI} < 0$ vs `Dfb`/`Cfb` $\Delta\text{GNDVI} > 0$ a parità di `day_of_year`) | Affiancare a `day_of_year` indicatori fisici universali da letteratura: **GDD** ($\max(0, T_{\text{avg}}-5)$), **Heat Stress** ($\max(0, T_{\max}-30)$), **DTR** e **VPD** (Tetens, *FAO-56*). |
| Risposta integrata del sistema suolo–pianta–clorofilla | Privilegiare architetture sequenziali causali end-to-end mask-aware (con `delta_t` continuo) rispetto a semplici medie temporali. |
| Rapporto di asimmetria dei quantili nel `train` da `0.35×` a `2.17×` al crescere di $V(t_0)$ | Condizionare la previsione residua e la testa `MonotonicQuantileHead` su `last_obs` e `target_delta_t`. |
| Rimbalzo ottico da cirri/ombre residue a $t_0$ (`clouds_t0 > 0` nel 34% del `train`) | Includere `cloud_cover_total` e le pendenze storiche clear-sky (`*_slope_clear_sky`) per separare senescenza reale da attenuazione atmosferica. |
| Bimodalità di `wind == 0` in 32/84 aree del `train` (>95% di zeri) vs 52/84 aree con sensore attivo | Confrontato su `val` `mask_wind_zeros: true` vs `drop_features: ["wind"]` → **promosso `drop_features: [wind]` (`mask_wind_zeros: false`)** su 3 seed. |

---

## 7. Appendice Diagnostica — Caratterizzazione Descrittiva degli Split di Benchmark (`id`, `ood_s`, `ood_t`)

> **Nota d'uso:** le statistiche descrittive seguenti non sono state usate per definire feature, soglie o iperparametri; servono unicamente come riferimento diagnostico *a posteriori* per interpretare le metriche di valutazione sugli split OOD.

1. **Composizione latitudinale di `ood_s` (`climate == "unknown"` nel 100% dei 25.576 campioni):**
   Mappando le latitudini riportate nei nomi dei file di `ood_s` (`36.25°N` … `60.75°N`) sulle 4 fasce MGRS europee (`S`, `T`, `U`, `V`):

   | Fascia latitudinale in `ood_s` | Campioni `ood_s` (%) | Picco GNDVI | $T_{\text{avg}}$ media | Orizzonte mediano Step 3 (p95) |
   |---|---:|---:|---:|---:|
   | **32–40°N (Sud / Mediterraneo)** | 3.053 (**11.9%**) | Marzo (`0.486`) | `20.5 °C` | **15 gg** (`35 gg`) |
   | **40–48°N (Sud-Centro Europa)** | 7.795 (**30.5%**) | Maggio (`0.570`) | `16.8 °C` | **20 gg** (`50 gg`) |
   | **48–56°N (Centro-Nord Europa)** | 13.088 (**51.2%**) | Giugno (`0.602`) | `14.9 °C` | **25 gg** (`55 gg`) |
   | **56–64°N (Nord / Boreale)** | 1.640 (**6.4%**) | Giugno (`0.632`) | `12.3 °C` | **25 gg** (`65 gg`) |

   Rispetto al `train` (57.2% `Csa + BSk`), `ood_s` presenta il **57.6%** dei campioni tra `48°N` e `61°N`, con nuvolosità più frequente che estende l'orizzonte mediano di Step 3 da 15 a 25 giorni.

2. **Anomalia climatica estiva 2022 nello split `ood_t` (stesse 80 aree di `train` e `id`):**
   Isolando i mesi estivi (Giugno–Agosto) sulle 80 aree comuni, nel **2022** (`ood_t`) le ondate di calore e la siccità europea portano $T_{\max}$ media estiva a **`29.23 °C`** (contro `27.85 °C` in `id` 2020), i picchi $>32\,^\circ\text{C}$ al **`72.6%`** delle finestre (contro `60.1%`) e il VPD medio a **`1.134 kPa`** (**+15.0%**), con un calo del `GNDVI` medio estivo da `0.514` (`id`) a **`0.498`** (`NDVI` da `0.479` a **`0.446`**).

3. **Verifica della copertura anemometrica post-2019:**
   Sulle stesse 80 aree, la quota di `wind == 0.0` scende dal 52.3% del `train` (2017–2020) all'`8–16%` in `id`/`ood_t` (ed è `<4%` su `ood_s`), confermando indipendentemente la natura strumentale dell'artefatto già individuato sulle 32 aree del `train`.
