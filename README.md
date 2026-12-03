# Deep_learning_project

Progetto del corso di **Deep Learning** – Laurea Magistrale in Ingegneria dei Sistemi Intelligenti, Università Campus Bio-Medico di Roma.

**Autori:** Tommaso Giannini, Flavia Romito, Erika Oliveri

---

## Indice

1. [La traccia del progetto](#1-la-traccia-del-progetto)
   - [1.1 Obiettivo](#11-obiettivo)
   - [1.2 Indici di vegetazione da prevedere](#12-indici-di-vegetazione-da-prevedere)
   - [1.3 Dataset](#13-dataset)
   - [1.4 Nuvole e campionamento irregolare](#14-nuvole-e-campionamento-irregolare)
   - [1.5 Split dei dati e generalizzazione](#15-split-dei-dati-e-generalizzazione)
   - [1.6 Parametri fissati e scelte libere](#16-parametri-fissati-e-scelte-libere)
   - [1.7 Output probabilistico e funzione di perdita](#17-output-probabilistico-e-funzione-di-perdita)
   - [1.8 Metriche di valutazione](#18-metriche-di-valutazione)
   - [1.9 Consegna](#19-consegna)
2. [Configurazione e iperparametri](#2-configurazione-e-iperparametri)
3. [Setup](#3-setup)
4. [Struttura del repository e stato dei lavori](#4-struttura-del-repository-e-stato-dei-lavori)
5. [Pipeline dati e contratto del batch](#5-pipeline-dati-e-contratto-del-batch)
6. [Risultati dell'EDA](#6-risultati-delleda)
7. [Addestramento e valutazione](#7-addestramento-e-valutazione)
8. [Risultati](#8-risultati)
9. [Punti aperti](#9-punti-aperti)

---

## 1. La traccia del progetto

### 1.1 Obiettivo

Il progetto riguarda la **previsione dello stato di salute della vegetazione** in Europa a partire da serie temporali satellitari e da dati meteorologici.

Bisogna prevedere **tre indici di vegetazione** (NDVI, GNDVI, EVI) **circa 14 giorni in avanti**, cioè per le **prossime 3 acquisizioni a cielo sereno** del satellite. Come input si usano le osservazioni passate a cielo sereno e le covariate meteo giornaliere (passate e future).

```
  storia (3 acquisizioni clear-sky passate) + meteo giornaliero
                          │
                          ▼
                    [ nostro modello ]
                          │
                          ▼
  3 indici × 3 passi futuri × 3 quantili (0.1, 0.5, 0.9)
```

### 1.2 Indici di vegetazione da prevedere

Gli indici si calcolano dalle bande spettrali di Sentinel-2 (Blue, Green, Red, Near-Infrared):

| Indice | Formula | Significato |
|---|---|---|
| **NDVI** – Normalized Difference Vegetation Index | $\dfrac{NIR - Red}{NIR + Red}$ | Indicatore standard del verde della chioma (*canopy greenness*) |
| **GNDVI** – Green NDVI | $\dfrac{NIR - Green}{NIR + Green}$ | Più sensibile al contenuto di clorofilla |
| **EVI** – Enhanced Vegetation Index | $2.5 \cdot \dfrac{NIR - Red}{NIR + 6\,Red - 7.5\,Blue + 1}$ | Satura meno sulla vegetazione densa e riduce le interferenze atmosferiche |

I valori stanno nell'intervallo $[-1, 1]$: valori vicini a $-1$ indicano suolo nudo, acqua, rocce o vegetazione morta, mentre valori che crescono verso $1$ indicano vegetazione viva, sana e in crescita.

### 1.3 Dataset

I dati provengono da **GreenEarthNet**:

- **Minicubi Sentinel-2**: 128 × 128 pixel a 20 m di risoluzione (circa 2.56 km di lato), con bande Blue, Green, Red e NIR, anni **2017–2022**.
- **Target clear-sky**: gli indici sono mediati sui pixel di coltura validi. Esistono solo per le date senza nuvole, quindi la serie è campionata in modo irregolare.
- **Meteo giornaliero (E-OBS)**: vento, umidità, radiazione solare, pioggia, pressione al livello del mare, temperatura (minima, media, massima).
- **Area geografica**: tutta Europa, dai climi mediterranei a quelli continentali e boreali (classi di Köppen-Geiger diverse). Prevalgono frumento, mais e altri cereali.

Le **21 feature** di input comprendono: meteo (8), copertura nuvolosa (3), calendario/termini di Fourier del giorno dell'anno (7) e i valori clear-sky di NDVI, GNDVI ed EVI (3).

### 1.4 Nuvole e campionamento irregolare

Quando passa sopra un'area nuvolosa il satellite non vede il suolo, e gli indici calcolati vengono sbagliati (vicini a $-1$). Se la copertura è parziale, la media sui pixel risulta falsata verso il basso. Per questo:

- **Vanno usati solo i target clear-sky**, sia in addestramento sia in valutazione. Nel dataset ci sono anche target calcolati su tutte le date (es. `NDVI all`), ma **non vanno usati**.
- Sentinel-2 passa nominalmente ogni 5 giorni, ma nella pratica ogni 3–7 giorni. Togliendo le date nuvolose, la serie dei target diventa **sparsa e irregolare**. Il meteo invece è **giornaliero e regolare**.

**Vincoli sul preprocessing:**

1. **Niente interpolazione**: i buchi restano `NaN`. Il modello li deve gestire con un **masking** o con un'architettura che accetta valori mancanti.
2. **Finestre già tagliate**: 3 acquisizioni passate (*lookback* = 3) → 3 acquisizioni future (*horizon* = 3, circa 14 giorni), con **stride 4**.
3. **Meteo futuro rumoroso**: alle covariate meteo future è già stato aggiunto rumore, per simulare una vera previsione meteo.
4. **Normalizzazione calcolata solo sul train**: viene fornito uno `scaler.json` (media, varianza, trasformazione `arcsinh`) stimato sul train ma **non ancora applicato**. Possiamo usarlo oppure definirne uno nostro, ma va sempre stimato solo sul train e poi applicato senza modifiche agli altri split.

### 1.5 Split dei dati e generalizzazione

Si addestra **una sola volta** e poi si misura quanto il modello generalizza nello **spazio** e nel **tempo**.

| Split | Ruolo | Dove | Quando | Campioni (traccia) | Campioni (nostra EDA su `DATA/`) |
|---|---|---|---|---|---|
| `train` | Addestramento | Regioni di training | 2017–2020 (fino al 30/05/2020) | 55.338 *(refuso)* | **104.699** (84 aree) |
| `id` | Test in-distribution | Vicino alle località di training | 2020 | 3.336 | 3.336 |
| `ood-s` | Test con spostamento spaziale | **Regioni mai viste** | 2017–2019 | 25.619 | 25.576 |
| `ood-t` | Test con spostamento temporale | Stesse località di `id` | **2021–2022** | 6.512 | 6.511 |
| *hidden* | Valutazione finale | Tenuto dai docenti, mai rilasciato | – | – | – |

> ℹ️ **Nota sugli split**: i numeri riportati nella traccia per il `train` (55.338 campioni, 2017–2019) contengono un **refuso confermato**. Vanno utilizzati **tutti i dati presenti nei vari split** in `DATA/` così come forniti (104.699 campioni per `train`, 3.336 per `id`, 25.576 per `ood-s`, 6.511 per `ood-t`), senza applicare filtri temporali o sottocampionamenti.

Regole:
- Si addestra **solo sullo split `train`**.
- `id`, `ood-s` e `ood-t` servono **solo per la valutazione**.
- Gli iperparametri si scelgono su un **sottoinsieme di validazione ricavato dal `train`**.

> Conta soprattutto **quanto il modello generalizza a regioni e anni mai visti**.

### 1.6 Parametri fissati e scelte libere

| Fisso per tutti i gruppi | A nostra scelta |
|---|---|
| Finestre: 3 passi passati → 3 passi futuri clear-sky, stride 4 | **Normalizzazione**: lo scaler fornito oppure uno nostro |
| Target: NDVI, GNDVI ed EVI, tutti e tre | **Valori mancanti**: masking, o modelli che accettano `NaN` |
| 21 feature (meteo, nuvole, Fourier del giorno dell'anno, indici clear-sky) | **Feature**: selezione, embedding, feature derivate |
| Buchi lasciati come `NaN` con maschere, senza interpolazione | **Architettura**: statistica, ricorrente (RNN/LSTM), convoluzionale, Transformer, foundation model, … |
| Meteo futuro già perturbato con rumore | **Loss e training**: qualsiasi obiettivo che produca i tre quantili |
| `scaler.json` stimato sul train, non applicato | |
| Addestramento solo sullo split `train` | |
| Output: quantili 0.1, 0.5, 0.9 per ogni indice e ogni passo | |
| Valutazione su `id`, `ood-s`, `ood-t` e split nascosto | |

### 1.7 Output probabilistico e funzione di perdita

Il modello deve fare una **previsione probabilistica**: non basta una stima puntuale, servono i **quantili 0.1, 0.5 (mediana) e 0.9** per ognuno dei 3 indici e dei 3 passi futuri, quindi **3 × 3 × 3 = 27 valori** per campione.

Una scelta naturale per la loss è la **pinball loss** (o *quantile loss*), che per un quantile $\tau \in \{0.1, 0.5, 0.9\}$ vale:

$$
L_\tau(y, \hat{q}_\tau) = \max\big(\tau\,(y - \hat{q}_\tau),\; (\tau - 1)\,(y - \hat{q}_\tau)\big)
$$

In alternativa si può usare il **CRPS** (*Continuous Ranked Probability Score*).

### 1.8 Metriche di valutazione

Il modello viene confrontato con il **modello di riferimento dei docenti**, usando gli stessi split, lo stesso orizzonte e metriche calcolate sulla **scala originale degli indici** (cioè dopo aver annullato la normalizzazione).

- **Accuratezza puntuale** sulla mediana ($q = 0.5$), per ogni indice e ogni split:
  - RMSE – *Root Mean Squared Error*
  - MAE – *Mean Absolute Error*
  - WMAPE – *Weighted Mean Absolute Percentage Error*
  - MASE – *Mean Absolute Scaled Error*
- **Incertezza** sui quantili 0.1, 0.5, 0.9:
  - CRPS
  - Pinball loss media
  - **Copertura** empirica dell'intervallo all'80% $[\hat{q}_{0.1}, \hat{q}_{0.9}]$

### 1.9 Consegna

- Il progetto vale il **25% del voto finale**.
- **Presentazione**: 12 minuti esatti, seguiti da domande. I gruppi sono gli stessi della presentazione del paper.
- **Repository del codice**:
  - codice pulito, commentato ed eseguibile dall'inizio alla fine;
  - `README.md` con setup, istruzioni per addestramento e valutazione, e risultati;
  - `requirements.txt` con versioni fissate.
- **Slide**: il file `.pptx` usato nella presentazione.
- **Scadenza**: da comunicare.
- Nella valutazione contano le metriche sugli split OOD, ma anche il **rigore metodologico**, la **pulizia del codice** e la **motivazione teorica delle scelte architetturali**.

---

## 2. Configurazione e iperparametri

Tutti gli iperparametri e i percorsi del progetto sono centralizzati nel file [`config.yaml`](config.yaml) nella cartella principale. Per cambiare un parametro o fare un nuovo esperimento basta modificare quel file, senza toccare il codice Python.

### Sezioni principali di `config.yaml`

- **`seed`**: seme per la riproducibilità degli esperimenti.
- **`data`**: percorso della cartella `DATA/`, nomi degli split (`train`, `id`, `ood_s`, `ood_t`), file dello scaler del train (`scaler_file`), frazione e criterio di validazione (`val_fraction`, `val_split_by`, `val_balance_climate`), `num_workers`.
- **`preprocessing`**: normalizzazione di feature e target, riempimento dei NaN, convenzione delle maschere, padding dinamico, `use_future_meteo`, `drop_features`, `add_delta_t`, `mask_wind_zeros` (mascheramento degli zeri anomali del vento) e `domain_features` (10 feature biofisiche della clorofilla e agrometeo derivate). Il significato di ogni parametro è in [`docs/batch_contract.md`](docs/batch_contract.md), sezione 5, e lo studio fisico è in [`docs/domain_eda.md`](docs/domain_eda.md).
- **`task`**: vincoli fissati dalla traccia (`targets`, `n_past`, `n_future`, `quantiles`) — **da non modificare**.
- **`model`**: modello da usare (`name`: `persistence`, `residual_mlp`, `gru_encdec` oppure `transformer`) e parametri di ciascun modello nel blocco `params.<nome>`. Viene letto solo il blocco del modello scelto, quindi per cambiare modello basta cambiare `name`.
- **`training`**: epoche, `batch_size`, `learning_rate`, `weight_decay`, `optimizer` (`adam`, `adamw`, `sgd`), `scheduler` (`cosine`, `plateau`, `none`, con `plateau_factor` e `plateau_patience` per `plateau`), `gradient_clip`, `early_stopping_patience` (con `null` si disattivano clipping ed early stopping), `loss` (default `pinball`), `coupling_weight` (penalità opzionale su NDVI/GNDVI solo in training; la validazione usa sempre Pinball pura; default `0.0` = spenta) e `device` (`auto` = `cuda → mps → cpu`, `cpu`, `cuda`, `mps`).
- **`output`**: cartella di salvataggio (`dir`) e nome dell'esperimento (`experiment_name`).

### Lettura dal codice

Il modulo [`src/config.py`](src/config.py) espone `load_config()`, che legge `config.yaml` e lo restituisce come dizionario Python:

```python
from src.config import load_config

cfg = load_config()
lr = cfg["training"]["learning_rate"]
batch_size = cfg["training"]["batch_size"]
```

---

## 3. Setup

```bash
# creare e attivare l'ambiente virtuale (testato con Python 3.14)
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# installare le dipendenze
pip install -r requirements.txt
```

**Dati.** La cartella `DATA/` non è versionata (vedi `.gitignore`). Va copiata nella cartella principale del progetto con la struttura fornita dal professore, cioè una sottocartella per split (`train_multi_output_clear_sky`, `val_chopped_multi_output_clear_sky`, `ood-s_chopped_multi_output_clear_sky`, `ood-t_chopped_multi_output_clear_sky`) contenente i file `.npz` e `.json` per area, più `scaler.json` nella cartella del train. I nomi delle cartelle sono in `config.yaml`, sezione `data.splits`.

**Test.**

```bash
python -m unittest discover tests
```

---

## 4. Struttura del repository e stato dei lavori

```
.
├── config.yaml                 # configurazione unica (iperparametri e percorsi)         [fatto]
├── requirements.txt            # dipendenze con versioni fissate                         [fatto]
├── main.py                     # punto di ingresso (comando train)                       [in corso]
├── docs/
│   ├── Traccia.pdf             # traccia ufficiale del progetto                          [fatto]
│   ├── batch_contract.md       # specifica del batch e dell'interfaccia modello–pipeline [fatto]
│   ├── domain_eda.md           # studio biofisico sulla clorofilla e driver agrometeo    [fatto]
│   └── eda_report.pdf          # report completo dell'EDA strutturale                    [fatto]
├── src/
│   ├── config.py               # load_config()                                           [fatto]
│   ├── contract.py             # costanti, tipo Batch, validatori, dummy batch           [fatto]
│   ├── eda.py                  # analisi esplorativa strutturale dei 4 split             [fatto]
│   ├── domain_eda.py           # Domain EDA (spettroscopia clorofilla, VPD, fenologia)   [fatto]
│   ├── preprocessing.py        # ArcsinhScaler, split train/val, feature di dominio      [fatto]
│   ├── dataset.py              # VegetationDataset CSR, padding dinamico, DataLoader     [fatto]
│   ├── metrics.py              # RMSE, MAE, WMAPE, MASE, CRPS, pinball, coverage         [fatto]
│   ├── losses.py               # Pinball Loss e build_loss()                             [fatto]
│   ├── train.py                # ciclo di addestramento, checkpoint, load_model_from_checkpoint  [fatto]
│   ├── eval.py                 # valutazione su id / ood-s / ood-t
│   ├── eval_plots.py           # grafici di training e diagnostica della valutazione
│   └── models/                 # architetture (baseline, RNN, Transformer)               [fatto]
│       ├── __init__.py         # registro dei modelli e build_model(cfg)                 [fatto]
│       ├── baselines.py        # persistenza e ResidualMLPBaseline                       [fatto]
│       ├── rnn.py              # Modello A: EncoderDecoderGRU (BiGRU + GRU causale)      [fatto]
│       ├── transformer.py      # Modello B: CrossAttentionForecaster (Transformer)         [fatto]
│       └── common.py           # testa dei quantili, input mask-aware, codifica tempo    [fatto]
└── tests/
    ├── test_contract.py        # test sul contratto del batch                            [fatto]
    ├── test_preprocessing.py   # test su scaler, split per area e feature di dominio     [fatto]
    ├── test_dataset.py         # test su Dataset, collate_fn e DataLoader reali          [fatto]
    ├── test_losses_and_common.py  # test su loss e componenti comuni dei modelli         [fatto]
    ├── test_metrics.py         # test sulle metriche di valutazione                      [fatto]
    ├── test_models.py          # test su baseline, GRU, Transformer e build_model        [fatto]
    └── test_train.py           # test su training loop, checkpoint e comando train       [fatto]
```

L'EDA strutturale si lancia con `python -m src.eda` (`runs/eda/`), mentre l'analisi biofisica del dominio si lancia con `python -m src.domain_eda` (`runs/domain_eda/`).

---

## 5. Pipeline dati e contratto del batch

Tutto il team lavora sullo stesso contratto, descritto per intero in [`docs/batch_contract.md`](docs/batch_contract.md) e verificato da [`src/contract.py`](src/contract.py). Questo permette di sviluppare pipeline, modelli, loss e metriche **in parallelo**, usando `make_dummy_batch()` al posto dei file `.npz`.

**Regole principali (invarianti):**

1. **Maschere**: `True` = mancante o padding, `False` = valido. È la stessa convenzione di `np.isnan` e di `key_padding_mask` di PyTorch.
2. **Nessuna interpolazione**: dopo la normalizzazione `standardization_arcsinh` le posizioni mancanti vengono riempite con `0.0`, **sempre accompagnate dalle maschere**. Nessun tensore float del batch contiene `NaN` o `Inf`. Poiché `0.0` coincide con la media standardizzata, **ogni modello deve usare le maschere come input** (ad esempio concatenando `(~mask).float()` alle feature), altrimenti non distingue "mancante" da "valore medio".
3. **Padding a destra e dinamico**: `history` e `future` hanno lunghezze variabili. I modelli non devono assumere lunghezze fisse né usare embedding posizionali appresi; devono supportare almeno 150 giorni (in `ood-s` si arriva a 126, nel train a 70). Per il tempo si usano i `delta_t` continui.
4. **Zero leakage**: lo scaler è stimato solo sul train; `future_noise` non entra mai nel batch; le colonne degli indici in `future` sono sempre mascherate; `climate` **non è mai un input** (vale `"unknown"` nel 100% di `ood-s`) ed è esposto solo per diagnostica.
5. **Output del modello**: `preds = model(batch)` con shape `(B, 3, 3, 3)` = (batch, step futuro, indice, quantile), nella stessa scala di `batch["target"]`, con quantili monotoni per costruzione.

**Ordine delle dimensioni:** step `[1, 2, 3]`, indici `[NDVI, GNDVI, EVI]`, quantili `[0.1, 0.5, 0.9]`.

**Valutazione:** le metriche si calcolano sempre sulla scala originale, applicando l'inversa dello scaler del train alle predizioni e confrontandole con `batch["target_raw"]`.

---

## 6. Risultati dell'EDA

Riassunto dell'analisi eseguita con `python -m src.eda` su tutti i campioni dei 4 split. I controlli di integrità sono passati senza errori (0 mismatch tra maschere e `NaN`).

| Split | Aree | Campioni | Intervallo date | `hist_len` mediana (max) | `fut_len` mediana (max) |
|---|---|---|---|---|---|
| `train` | 84 | 104.699 | 2017-05-14 … 2020-05-30 | 11 (66) | 20 (70) |
| `id` | 80 | 3.336 | 2020-01-11 … 2020-12-09 | 16 (71) | 20 (105) |
| `ood_s` | 50 | 25.576 | 2017-01-10 … 2019-12-09 | 16 (126) | 20 (115) |
| `ood_t` | 80 | 6.511 | 2021-01-10 … 2022-12-09 | 11 (71) | 20 (90) |

**Struttura dei dati**

- Ogni `history` contiene esattamente 3 osservazioni clear-sky, la prima al giorno 0 e la terza all'ultimo giorno; le sequenze sono giornaliere e contigue.
- L'orizzonte effettivo dei 3 target ha mediana 5, 10 e 20 giorni (step 1, 2, 3) nel train, con code molto lunghe fuori distribuzione (fino a 105–115 giorni). I 14 giorni "nominali" sono solo un'approssimazione.
- Gli split `id` e `ood_t` condividono 80 aree, tutte presenti nel train. `train` e `ood_s` non hanno aree in comune (`ood_s` è raggruppato per fasce di latitudine, 36.25–60.75).
- Le aree nel train sono molto sbilanciate: `29SND` da sola ha 9.467 campioni (9%), mentre `30UWD` ne ha 3 e `30UUA` 4.

**Target**

- Tutti i valori sono in $[-1, 1]$, senza `NaN`.
- Correlazione molto forte tra gli indici nel train: NDVI–GNDVI 0.949, NDVI–EVI 0.885, GNDVI–EVI 0.797. Questo giustifica un modello **multi-task condiviso** che preveda i tre indici insieme.
- Shift spaziale evidente in `ood_s` (NDVI medio 0.489 contro 0.446 del train; EVI medio 0.380 contro 0.322).

**Insidie strutturali e di schema individuate**

1. **`climate` è `"unknown"` nel 100% di `ood_s`** (nel train è lo 0.5%): per vincolo di schema non va mai usata come input, ma solo per diagnostica e per stratificare la validazione interna.
2. **Anomalia strumentale sul vento nel `train`**: già dentro il `train` 32 aree su 84 presentano `wind == 0.0` in >95% dei giorni (52.3% complessivo del `train`, contro valori fisiologici positivi nelle altre 52 aree e negli altri split), indice di stazioni anemometriche E-OBS mancanti codificate come `0.0` anziché `NaN`.
3. **`NaN` sulle variabili meteo**: i `NaN` non riguardano solo gli indici clear-sky ma anche i sensori meteo (già presenti nel `train` e 3–6 volte più frequenti nella diagnostica di `id` e `ood_t`). In linea con i vincoli della traccia, il modello riceve sempre le maschere element-wise complete (`history_mask`, `future_mask`).
4. **Rumore del meteo futuro crescente con l'orizzonte**: nel `train` il rumore sintetico sulle previsioni meteo passa da circa il 5–10% della deviazione standard al giorno +1 fino a circa il 10–21% al giorno +25.

**Baseline di persistenza** (previsione = ultima osservazione clear-sky, per tutti e 3 gli step): è il riferimento minimo da battere. L'errore cresce con lo step ed è più alto fuori distribuzione, in particolare su `ood_s`. Valori sulla scala originale (dettaglio completo in `runs/eda/eda_summary.json`):

**MAE (media sui 3 step, e per step 1 / 2 / 3)**

| Split | NDVI | GNDVI | EVI |
|---|---|---|---|
| `train` | 0.061 (0.048 / 0.061 / 0.074) | 0.050 (0.043 / 0.049 / 0.057) | 0.056 (0.045 / 0.055 / 0.067) |
| `id` | 0.074 (0.060 / 0.074 / 0.088) | 0.061 (0.054 / 0.062 / 0.069) | 0.072 (0.060 / 0.072 / 0.086) |
| `ood_s` | 0.095 (0.077 / 0.096 / 0.113) | 0.081 (0.070 / 0.081 / 0.092) | 0.100 (0.081 / 0.100 / 0.119) |
| `ood_t` | 0.077 (0.062 / 0.076 / 0.093) | 0.065 (0.057 / 0.064 / 0.074) | 0.077 (0.063 / 0.076 / 0.091) |

**RMSE (media sui 3 step)**

| Split | NDVI | GNDVI | EVI |
|---|---|---|---|
| `train` | 0.101 | 0.089 | 0.095 |
| `id` | 0.120 | 0.108 | 0.125 |
| `ood_s` | 0.152 | 0.138 | 0.162 |
| `ood_t` | 0.125 | 0.114 | 0.127 |

Un modello utile deve scendere chiaramente sotto questi valori, soprattutto su `ood_s` e agli step 2–3, dove la persistenza peggiora di più.

### Studio del dominio sulla Clorofilla (Domain EDA)

Lo studio di dominio (dettagli e formule in [`docs/domain_eda.md`](docs/domain_eda.md), generato con `python -m src.domain_eda`) ha tradotto la letteratura biofisica/agronomica e l'analisi empirica sul **solo split `train`** ($N = 104.699$, zero *test-set peeking*) in un set modulare di feature derivate attivabili per ablation da `config.yaml`:

- **Saturazione di Beer-Lambert e indici spettrali derivati (*Gitelson et al., 1996, 2003*)**: nel `train`, sopra $\text{EVI} > 0.50$ la sensibilità dell'NDVI crolla del **−55.7%** per saturazione della banda Red, mentre il *Chlorophyll Index Green* $\text{CI}_{\text{green}} = \frac{2\,\text{GNDVI}}{1 - \text{GNDVI}}$ cresce linearmente (**+11.0%**) e il rapporto ricostruito $\text{Green}/\text{Red}$ individua la soglia ottica suolo/chioma verde a $\text{NDVI} \approx 0.565$.
- **Inversione fenologica Nord–Sud già interna al `train` e driver fisiologici (*FAO-56; Porter & Gawith, 1999*)**: dentro il `train` la variazione primaverile di clorofilla ha segno opposto a parità di `day_of_year` tra climi mediterranei/semi-aridi (`Csa + BSk`, 57.2% del `train`, già in senescenza ad aprile–maggio) e climi temperati/continentali/boreali (`Cfb + Dfb + Dfc`, 36.3% del `train`, in pieno *green-up*). Poiché `climate` non è utilizzabile in input su regioni inedite, per disambiguare il calendario astronomico vengono affiancati gli indicatori fisiologici canonici dei cereali: **GDD** ($\max(0, T_{\text{avg}} - 5)$), **Heat Stress** ($\max(0, T_{\max} - 30)$), **DTR** e **VPD** (equazione di Tetens su $T_{\text{avg}}$ e umidità relativa, miglior predittore meteo singolo sulle colture attive del `train` con $\rho = -0.282$ su $\Delta\text{GNDVI}$ e fino a $\rho = -0.288$ valutato a $T_{\max}$).
- **Nubi residue a $t_0$ e bimodalità `wind == 0` nel `train`**: nel 34.0% delle finestre del `train` il giorno *clear-sky* $t_0$ presenta nubi sottili/ombre residue (`cloud_cover_total > 0`) che causano un rimbalzo ottico apparente a Step 1; inoltre già all'interno del `train` 32 aree su 84 presentano `wind == 0` in >95% dei giorni (stazioni E-OBS mancanti codificate con `0.0`), gestito tramite `mask_wind_zeros: true`.

> Tutte le trasformazioni e statistiche di scaling delle feature derivate sono stimate **esclusivamente sul `train`**; la loro inclusione definitiva rispetto alle sole 21 feature grezze ($F = 31$ vs $F = 21$) viene decisa tramite ablation study sul sottoinsieme di validazione `val`.

---

## 7. Addestramento e valutazione

- **Addestramento**: `python main.py train`, con parametri letti da `config.yaml` (dettagli nella sezione "Training loop" qui sotto).
- **Valutazione e metriche** ([`src/metrics.py`](src/metrics.py)): `evaluate_predictions` calcola RMSE, MAE, WMAPE, MASE, CRPS, pinball loss e copertura all'80% (sia complessivi sia per coppia orizzonte/indice) sulla scala originale (de-normalizzando le predizioni `(B, 3, 3, 3)` sull'asse target tramite `ArcsinhScaler.inverse_transform_predictions` in [`src/preprocessing.py`](src/preprocessing.py)); `evaluate_predictions_by_group` calcola anche la macro-media per area (utile su `ood_s` per evitare che le aree più grandi dominino).
- **Validazione**: sottoinsieme del train separato **per area** (`val_split_by: area`), bilanciato per numero di campioni e classi di Köppen (`val_balance_climate: true`).
- **Riferimenti**: baseline di persistenza e modello dei docenti.

### Loss e componenti comuni dei modelli

Questi blocchi sono condivisi da tutte le architetture e sono già implementati e testati (`tests/test_losses_and_common.py`).

- **Loss** ([`src/losses.py`](src/losses.py)): **Pinball Loss** media sui quantili 0.1, 0.5, 0.9, che esclude i target con `target_mask == True`. Supporta una penalità opzionale di accoppiamento NDVI/GNDVI (`training.coupling_weight`, attiva solo in training; la validazione usa sempre Pinball pura). Si costruisce da `config.yaml` tramite `build_loss(cfg)`.
- **Testa dei quantili** (`MonotonicQuantileHead` in [`src/models/common.py`](src/models/common.py)): per ogni step e indice prevede la mediana e due scarti positivi (`softplus`), quindi $\hat{q}_{0.1} \le \hat{q}_{0.5} \le \hat{q}_{0.9}$ vale sempre, senza *quantile crossing*. Supporta sia una proiezione lineare compatta sia 3 piccole teste non lineari dedicate a NDVI, GNDVI ed EVI (`head_hidden_dim`). Con `residual=True` (default) riceve `last_obs` in skip-connection (per calibrare gli scarti asimmetrici in funzione del livello attuale) e prevede la variazione rispetto a `last_obs`.
- **Input mask-aware** (`build_step_features`): per ogni giorno affianca ai valori i flag di presenza `(~mask)` e il tempo relativo `delta_t / 30`, così il modello distingue un dato mancante (riempito con `0.0`) da un valore nella media. Il numero di feature è letto dai dati, quindi funziona anche con `drop_features` e `domain_features`.
- **Codifica del tempo** (`ContinuousTimeEncoding`): codifica sinusoidale di `delta_t` (periodi da 4 a 1000 giorni), senza parametri appresi, valida per sequenze di qualsiasi lunghezza (anche oltre i 126 giorni di `ood_s`).
- **Trend storici clear-sky** (`extract_clear_sky_trends`): estrae dai 3 passaggi clear-sky di `history` le variazioni ($\Delta I$) e le velocità di crescita/decadimento ($\Delta I / \Delta t$) di NDVI, GNDVI ed EVI (per un'ablation completamente priva di pendenze, disattivare sia `use_trend_features: false` sia `*_slope_clear_sky` in `domain_features`).

### Baseline

Le baseline sono in [`src/models/baselines.py`](src/models/baselines.py) e si scelgono con `model.name` in `config.yaml` (test in `tests/test_models.py`).

- **Persistenza** (`persistence`): prevede per tutti e 3 gli step l'ultima osservazione clear-sky (`last_obs`), con i tre quantili coincidenti. Non ha parametri ed è il riferimento minimo da battere.
- **MLP residuo** (`residual_mlp`): per ciascuno dei 3 step costruisce un vettore di dimensione fissa con la media della history e il giorno $t_0$, la media del futuro **solo fino al giorno del target** (riassunto causale: lo step 1 non vede il meteo successivo) e il giorno del target, i trend storici clear-sky (`use_trend_features`), più la codifica dell'orizzonte `target_delta_t`. Il vettore passa in un MLP (`Linear → LayerNorm → GELU → Dropout`, 2 strati da 128 neuroni) e nella testa dei quantili con previsione residua. Le medie perdono l'ordine dei giorni: è il limite che i modelli sequenziali dovranno superare.

### Modelli principali

- **Modello A — Encoder–Decoder GRU** (`gru_encdec` in [`src/models/rnn.py`](src/models/rnn.py)): legge passato e futuro giorno per giorno (`BiGRU` su `history`, `GRU` causale su `future`) gestendo lunghezze variabili con `pack_padded_sequence`, e prevede i 3 quantili nei giorni `future_target_positions`.
- **Modello B — Transformer con Cross-Attention** (`transformer` in [`src/models/transformer.py`](src/models/transformer.py)): Encoder Transformer su `history` e Decoder causale su `future` con cross-attention verso la storia passata, ingresso con gating stile TFT (`GLU`, disattivabile con `use_gating: false` per ablation) e `key_padding_mask` nativa sui giorni di padding.

### Training loop

Il ciclo di addestramento è in [`src/train.py`](src/train.py) e si lancia da [`main.py`](main.py) (test in `tests/test_train.py`).

```bash
python main.py train                                         # addestra il modello di config.yaml sui dati veri
python main.py train --model gru_encdec --name gru_encdec    # sceglie il modello e il nome da terminale
python main.py train --dummy                                 # prova la pipeline con batch sintetici (senza DATA/)
python main.py train --epochs 5 --name prova                 # override di epoche e nome dell'esperimento
python main.py train --output-dir runs/mio                   # cartella esatta degli output
```

Per ogni epoca addestra sul train, misura la Pinball Loss sulla validazione (il sottoinsieme del train separato per area) e aggiorna il learning rate. Tutto è configurabile dalla sezione `training` di `config.yaml`:

- **Optimizer**: `adamw` (default), `adam` o `sgd` con momentum.
- **Scheduler**: `cosine` (default, il learning rate scende fino a 0 lungo le epoche), `plateau` (lo riduce quando la validazione non migliora) o `none`.
- **Gradient clipping** (`gradient_clip: 1.0`): limita la norma del gradiente per evitare picchi su batch estremi.
- **Early stopping** (`early_stopping_patience: 10`): ferma l'addestramento se la validazione non migliora per 10 epoche e restituisce i pesi dell'epoca migliore, non dell'ultima.
- **Riproducibilità**: `seed` fissa i generatori casuali; due addestramenti con lo stesso seed danno le stesse loss.

Gli output sono in `runs/<output.experiment_name>/`:

| File | Contenuto |
|---|---|
| `best.pt` | pesi dell'epoca migliore, configurazione usata, `num_features`, `best_val_loss`, `best_epoch`, `seed` |
| `config_used.yaml` | copia leggibile della configurazione dell'esperimento |
| `history.json` | loss di train e di validazione, learning rate e durata di ogni epoca |

**Caricare un modello addestrato** (ad esempio nella valutazione): il checkpoint contiene la propria configurazione, quindi il modello si ricrea correttamente anche se nel frattempo `config.yaml` è cambiato.

```python
from src.train import load_model_from_checkpoint

model, ckpt = load_model_from_checkpoint("runs/default/best.pt", device="cpu")
preds = model(batch)   # (B, 3, 3, 3) = (batch, step, indice, quantile), quantili ordinati
```

La persistenza non ha parametri: `train()` misura la loss una sola volta e salva comunque `best.pt`, così la valutazione tratta tutti i modelli allo stesso modo.

---

## 8. Risultati

Per valutare un checkpoint già addestrato sui tre split `id`, `ood_s` e `ood_t`:

```bash
python main.py eval runs/default/best.pt
```

Il comando accetta anche più checkpoint e li confronta in `runs/eval_summary/summary.csv` e `summary.md`. Accanto a ogni checkpoint salva `eval/metrics.json` e i grafici PNG.

| File in `eval/plots/` | Contenuto |
|---|---|
| `training_loss.png` | Loss di train e validazione per epoca, con l'epoca migliore. Richiede `history.json` |
| `<split>/coverage.png` | Copertura osservata dell'intervallo q10–q90 per indice e step, con riferimento nominale dell'80% |
| `<split>/mae_by_climate.png` | MAE della mediana per indice e classe climatica, per gli split con classi note |
| `<split>/mae_by_season.png` | MAE della mediana per indice e stagione meteorologica alla data di fine storico |
| `<split>/prediction_intervals.png` | Osservazioni, mediana prevista e banda q10–q90 nei giorni effettivi dei target, su un massimo di tre finestre campionate con seme fisso |

Il MAE per gruppo è calcolato sulla scala originale, sui target validi dei tre step. Nei grafici `n` indica il numero di finestre nel gruppo. Il JSON riporta anche il numero di target validi per indice. Per `ood_s`, il confronto tra gruppi è disponibile per stagione. Una nota nel riepilogo segnala che la classe climatica è sconosciuta per il 100% delle finestre.

Usa `--splits id` per valutare solo lo split ID o `--no-plots` per esportare solo le metriche e le tabelle standard.

---

## 9. Punti aperti

- [x] **Dimensione e periodo del train**: chiarito che il valore nella traccia (55.338 campioni, 2017–2019) è un refuso; vanno usati tutti i dati presenti nei vari split di `DATA/` (104.699 campioni nel `train`) senza filtri.
- [x] **Qualità dello split di validazione per area**: implementato e testato lo split per area bilanciato su volume e classi di Köppen (`src/preprocessing.py`).
- [x] **Script di valutazione** (`src/eval.py` e `python main.py eval`) per generare report e grafici su `id`, `ood_s` e `ood_t`.
- [ ] **Ablation su `wind == 0` e feature di dominio**: confrontare sui modelli `mask_wind_zeros: true` vs `drop_features: ["wind"]` e l'impatto delle 10 `domain_features` ($F = 31$ vs $F = 21$).
- [ ] **Scelta dell'architettura finale** tramite confronto sperimentale tra `residual_mlp`, `gru_encdec` e `transformer` (e relative ablation).
- [ ] **Definizione di MASE** (scala di normalizzazione, ad esempio errore della persistenza sul train) da fissare e documentare.
- [ ] **Versioni di Python e delle librerie**: verificare che quelle in `requirements.txt` corrispondano a quelle realmente usate dal team.
- [ ] Scadenza della consegna e organizzazione della presentazione (12 minuti).
