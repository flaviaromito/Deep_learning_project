# Intervalli di confidenza bootstrap per area

Le finestre della stessa area geografica condividono suolo, clima e calendario fenologico, quindi non sono indipendenti. Per stimare l’incertezza sulle metriche principali e sui confronti tra modelli si usa un cluster bootstrap per area (`B = 2000` repliche, intervalli al 95% ai percentili 2,5°–97,5°): `80` aree su `id` e `ood_t`, `50` su `ood_s`. I confronti tra due modelli sono appaiati sulle stesse aree estratte in ogni replica; gli offset CQR restano fissati sulle `55.298` finestre OOF (per il bundle finale 5-fold) o sulla validazione interna `val` (per le ablazioni a singolo seed). I valori completi sono nel [CSV dei risultati](figures/bootstrap_ci/bootstrap_ci.csv).

## Risultati principali dell’ensemble finale (5-fold, 20 modelli)

Metriche di `ensemble_4arch_kfold5_weighted+cqr` (4 famiglie × 5 fold geografici = 20 modelli, pesi sul simplesso e CQR standard per passo stimati su 55.298 finestre OOF, media sui tre indici) e differenza appaiata rispetto a `probabilistic_persistence` (non calibrata con CQR, come nella tabella del README):

| Split | MASE (IC 95%) | CRPS (IC 95%) | Copertura 80% (IC 95%) | Δ MASE vs persistenza | Δ CRPS vs persistenza | Δ Copertura vs persistenza |
|---|---:|---:|---:|---:|---:|---:|
| `id` *(80 aree)* | 0,713 [0,686; 0,741] | 0,0296 [0,0277; 0,0316] | 78,3% [76,9%; 79,6%] | **−0,289** [−0,317; −0,261] | **−0,0151** [−0,0173; −0,0132] | **+3,4** [+1,7; +5,1] pp |
| `ood_s` *(50 aree)* | 0,709 [0,695; 0,723] | 0,0392 [0,0364; 0,0417] | 75,3% [74,4%; 76,2%] | **−0,295** [−0,308; −0,281] | **−0,0207** [−0,0226; −0,0187] | **+7,5** [+4,8; +9,8] pp |
| `ood_t` *(80 aree)* | 0,738 [0,716; 0,761] | 0,0325 [0,0300; 0,0352] | 76,2% [74,7%; 77,7%] | **−0,264** [−0,286; −0,242] | **−0,0146** [−0,0162; −0,0131] | **+2,1** [+0,4; +3,8] pp |

Tutti gli intervalli di differenza rispetto a `probabilistic_persistence` escludono lo zero su **MASE**, **CRPS** e **copertura 80%** in **tutti e tre gli split di test** (`id`, `ood_s`, `ood_t`).

## Confronto con le singole famiglie 5-fold (`+cqr`)

Differenza appaiata Δ MASE (valori negativi favoriscono l’ensemble finale a 4 famiglie; in grassetto gli IC al 95% che escludono lo zero):

| Confronto | `id` Δ MASE (IC 95%) | `ood_s` Δ MASE (IC 95%) | `ood_t` Δ MASE (IC 95%) |
|---|---:|---:|---:|
| `ensemble_4arch_kfold5_weighted` − `ensemble_3arch_dl` *(solo DL, 15 mod.)* | **−0,003** [−0,007; −0,000] | **−0,004** [−0,006; −0,002] | **−0,008** [−0,010; −0,006] |
| `ensemble_4arch_kfold5_weighted` − `residual_mlp_kfold5` | **−0,021** [−0,027; −0,016] | **−0,019** [−0,023; −0,015] | **−0,018** [−0,023; −0,013] |
| `ensemble_4arch_kfold5_weighted` − `gru_encdec_kfold5` | **−0,018** [−0,025; −0,011] | **−0,021** [−0,025; −0,018] | **−0,022** [−0,028; −0,017] |
| `ensemble_4arch_kfold5_weighted` − `transformer_kfold5` | **−0,015** [−0,021; −0,008] | **−0,020** [−0,025; −0,016] | **−0,021** [−0,027; −0,017] |
| `ensemble_4arch_kfold5_weighted` − `gbdt_kfold5` | **−0,039** [−0,049; −0,028] | **−0,043** [−0,050; −0,035] | **−0,021** [−0,030; −0,013] |

L’ensemble finale a 4 famiglie × 5 fold supera significativamente ogni singola famiglia (e anche l’ensemble 5-fold a 3 architetture solo DL) su **tutti e tre gli split di test**, sia in MASE sia in CRPS (tutti gli IC al 95% escludono lo zero).

## Ablazioni (`F = 27`) e variabilità tra seed

Il bootstrap sui test misura l’incertezza campionaria sulle aree a pesi fissati, non la varianza dovuta al seed di addestramento. Per distinguere i due effetti, la tabella affianca alle sette ablazioni (`F = 27`, `seed 42`, pre-CQR) lo scarto osservato tra tre seed (`43 − 42` e `44 − 42`, pre-CQR) sulle quattro famiglie in regime single-fold:

| Variante − riferimento | `id` Δ MASE (IC 95%) | `ood_s` Δ MASE (IC 95%) | `ood_t` Δ MASE (IC 95%) | Effetto principale |
|---|---|---|---|---|
| `abl_mlp_no_future_meteo` − `mlp_42` | **+0,044** [+0,029; +0,058] | +0,013 [−0,004; +0,029] | **+0,021** [+0,006; +0,033] | Peggioramento netto ovunque (`CRPS ood_s` **+0,0019** [+0,0008; +0,0029]) |
| `abl_mlp_no_domain_no_trends` − `mlp_42` | **+0,028** [+0,019; +0,037] | **−0,015** [−0,029; −0,001] | +0,005 [−0,005; +0,015] | Netto peggioramento su `id`; su `ood_s` riflette il trade-off di `domain_features` |
| `abl_mlp_no_delta_t` − `mlp_42` | **+0,014** [+0,007; +0,021] | +0,000 [−0,010; +0,011] | −0,002 [−0,012; +0,007] | Peggioramento netto su `id` (e `val` +0,028); su OOD neutro entro varianza del seed |
| `abl_mlp_with_wind` − `mlp_42` | **+0,010** [+0,001; +0,018] | −0,011 [−0,026; +0,003] | **−0,019** [−0,031; −0,007] | Peggiora `id` (e `val` +0,022); su OOD entro spread del seed `42` |
| `abl_mlp_no_residual` − `mlp_42` | +0,006 [−0,004; +0,015] | **−0,020** [−0,035; −0,005] | **−0,014** [−0,025; −0,004] | Neutro su `id`; scarto su OOD entro la varianza tra seed di `residual_mlp_seed42` |
| `abl_mlp_coupling_01` − `mlp_42` | +0,005 [−0,004; +0,015] | −0,013 [−0,027; +0,001] | **−0,015** [−0,027; −0,004] | Peggiora `val` (+0,027); su test neutro rispetto allo spread del seed |
| `abl_transformer_no_gating` − `trf_42` | **+0,014** [+0,003; +0,024] | **+0,012** [+0,007; +0,016] | +0,003 [−0,005; +0,012] | Rimuovere il gating GLU peggiora significativamente `id` e `ood_s` |
| *Riferimento seed `residual_mlp` (43/44 − 42)* | −0,006 / **−0,009** | **−0,021** / **−0,026** | **−0,020** / **−0,025** | Scarto copertura fino a `+3,7` pp |
| *Riferimento seed `gru_encdec` (43/44 − 42)* | **+0,010** / +0,007 | **+0,021** / **+0,010** | **+0,010** / +0,004 | Scarto copertura fino a `+4,5` pp |
| *Riferimento seed `transformer` (43/44 − 42)* | −0,004 / +0,002 | **+0,008** / **+0,010** | **−0,013** / **−0,009** | Scarto copertura fino a `+5,2` pp |
| *Riferimento seed `gbdt` (43/44 − 42)* | +0,000 / −0,001 | +0,000 / +0,000 | +0,000 / +0,001 | Scarto copertura fino a `+0,4` pp |

- **Effetti solidi oltre l'incertezza:** su `id`, rimuovere `future_meteo` (`+0,044`), `domain+trends` (`+0,028`), `delta_t` (`+0,014`), includere `wind` (`+0,010`), o togliere il gating GLU nel Transformer (`+0,014`, e `+0,012` su `ood_s`) peggiora significativamente la MASE ben oltre la varianza campionaria sulle aree (mentre su `val` rimuovere `future_meteo`, `trends`, `delta_t`, `residual` o attivare `with_wind`/`coupling_01`/`area_weight_10` peggiora nettamente oltre la std 3-seed `±0,008`).
- **Attenzione allo spread tra seed su OOD:** poiché `residual_mlp_seed42` è il seed con errore OOD più alto dei tre (`seed 43/44 − 42` arriva a `−0,026` su `ood_s` e `−0,025` su `ood_t`), scarti negativi fino a `−0,020` su `ood_s`/`ood_t` per varianti addestrate sul solo `seed 42` rientrano nella variabilità stocastica del singolo seed.

## Limiti e riproduzione

- L’incertezza è calcolata a checkpoint e offset CQR fissati: non include la varianza del riaddestramento né la varianza della calibrazione CQR (stimata sulle `55.298` finestre OOF sulle 31 aree per l’ensemble finale, o su `val` per le ablazioni).
- Per riprodurre il bootstrap sulle ablazioni dopo aver esportato le predizioni con `main.py eval ... --save-preds` (e sui risultati 5-fold dopo `python -m src.kfold --eval-only --save-preds`):

```bash
python -m src.bootstrap_ci --output-dir docs/figures/bootstrap_ci
```
