# Metodologia

Documento gerado em 2026-04-05 a partir dos artefatos em `reports/tables`, `reports/figures` e `runs`.

## Objetivo
Este documento consolida a metodologia executada no repositório, a matriz completa de experimentos, a lista de runs utilizadas e os resultados completos que sustentam a redação do paper. O objetivo foi registrar, em um único arquivo, tanto a explicação metodológica quanto os resultados numéricos finais e intermediários.

## Escopo Experimental Consolidado
- Entradas principais: `SMAP`, `MSL`, `SWaT`, `WADI`.
- Famílias principais de modelo na tabela central: `GRU Forecaster`, `Temporal Autoencoder`, `CMAD-LFA`.
- Seeds da tabela principal: `42`, `1337`, `2025`.
- Entradas da tabela principal: `36` linhas (`4 datasets x 3 modelos x 3 seeds`).
- Resumos cross-dataset de baixo FAR: `12` linhas.
- Runs de calibração: `24`.
- Runs de robustez por dropout: `16`.
- Entradas do sweep WADI horizon/window: `18`.
- Runs do pacote WADI EPIC2 preservadas no estudo de caso: `8`.
- Total de nomes de run explicitamente referenciados neste documento: `102`.

## Protocolo Geral
As experiências seguiram a arquitetura e o protocolo já implementados no projeto: normalização por dataset, janelamento temporal, backbone temporal, heads preditiva/reconstrutiva/cross-sensor, score híbrido, calibração conformal, seleção de smoothing no conjunto de validação e avaliação com foco em low-FAR. As métricas centrais foram `FAR`, `recall@FAR<=0.01`, `recall@FAR<=0.05`, `restricted_PR_AUC`, `event-F1` e `mean_time_to_detection`.

### Configuração-base dos dados
- `SMAP`: `window_size=128`, `horizon=1`, `stride=1`, normalização robusta, grouping por correlação.
- `MSL`: `window_size=128`, `horizon=1`, `stride=1`, normalização robusta, grouping por correlação.
- `SWaT`: `window_size=128`, `horizon=1`, `stride=1`, normalização robusta, grouping manual.
- `WADI`: `window_size=128`, `horizon=1`, `stride=1`, normalização robusta, grouping manual.

### Configuração-base dos modelos
- `GRU Forecaster`: baseline preditivo puro.
- `Temporal Autoencoder`: baseline reconstrutivo puro.
- `CMAD-LFA`: backbone `TCN` por padrão, `hidden_dim=96`, `dropout=0.1`, `score_weights={pred:1,recon:1,cross:1}`, `loss_weights={pred:1,recon:1,cross:0.5}`, calibração `split conformal` por padrão e seleção automática de smoothing em validação.

### Experimentos derivados
- Inversão de ranking: derivada da tabela principal seeded.
- Calibração: reavaliação dos checkpoints `CMAD-LFA` atuais com `fixed`, `split` e `rolling`, usando como base o checkpoint `seed=1337` de cada dataset.
- Matched-FAR: análise derivada por sweep de thresholds nos scores já salvos, sem retreino.
- Robustez a dropout: reavaliação do checkpoint `CMAD-LFA` com mascaramento de canais apenas no contexto de teste.
- Sweep `WADI horizon/window`: retreinos exploratórios com orçamento reduzido (`epochs=6`, `early_stopping_patience=2`) e `label_reduction=any` para `horizon>1`.

## Inventário Completo de Runs

### Runs da tabela principal seeded
- `msl_full`
- `paper_main_msl_cmad_full_seed1337`
- `paper_main_msl_cmad_full_seed2025`
- `paper_main_msl_gru_forecaster_seed1337`
- `paper_main_msl_gru_forecaster_seed2025`
- `paper_main_msl_gru_forecaster_seed42`
- `paper_main_msl_temporal_autoencoder_seed1337`
- `paper_main_msl_temporal_autoencoder_seed2025`
- `paper_main_msl_temporal_autoencoder_seed42`
- `paper_main_smap_cmad_full_seed1337`
- `paper_main_smap_cmad_full_seed2025`
- `paper_main_smap_gru_forecaster_seed1337`
- `paper_main_smap_gru_forecaster_seed2025`
- `paper_main_smap_gru_forecaster_seed42`
- `paper_main_smap_temporal_autoencoder_seed1337`
- `paper_main_smap_temporal_autoencoder_seed2025`
- `paper_main_smap_temporal_autoencoder_seed42`
- `paper_main_swat_cmad_full_seed1337`
- `paper_main_swat_cmad_full_seed2025`
- `paper_main_swat_gru_forecaster_seed1337`
- `paper_main_swat_gru_forecaster_seed2025`
- `paper_main_swat_gru_forecaster_seed42`
- `paper_main_swat_temporal_autoencoder_seed1337`
- `paper_main_swat_temporal_autoencoder_seed2025`
- `paper_main_swat_temporal_autoencoder_seed42`
- `paper_main_wadi_cmad_full_seed1337`
- `paper_main_wadi_cmad_full_seed2025`
- `paper_main_wadi_gru_forecaster_seed1337`
- `paper_main_wadi_gru_forecaster_seed2025`
- `paper_main_wadi_gru_forecaster_seed42`
- `paper_main_wadi_temporal_autoencoder_seed1337`
- `paper_main_wadi_temporal_autoencoder_seed2025`
- `paper_main_wadi_temporal_autoencoder_seed42`
- `smap_full`
- `swat_full`
- `wadi_full`

### Runs do estudo de calibração
- `paper_calibration_msl_fixed_a001`
- `paper_calibration_msl_fixed_a005`
- `paper_calibration_msl_rolling_a001`
- `paper_calibration_msl_rolling_a005`
- `paper_calibration_msl_split_a001`
- `paper_calibration_msl_split_a005`
- `paper_calibration_smap_fixed_a001`
- `paper_calibration_smap_fixed_a005`
- `paper_calibration_smap_rolling_a001`
- `paper_calibration_smap_rolling_a005`
- `paper_calibration_smap_split_a001`
- `paper_calibration_smap_split_a005`
- `paper_calibration_swat_fixed_a001`
- `paper_calibration_swat_fixed_a005`
- `paper_calibration_swat_rolling_a001`
- `paper_calibration_swat_rolling_a005`
- `paper_calibration_swat_split_a001`
- `paper_calibration_swat_split_a005`
- `paper_calibration_wadi_fixed_a001`
- `paper_calibration_wadi_fixed_a005`
- `paper_calibration_wadi_rolling_a001`
- `paper_calibration_wadi_rolling_a005`
- `paper_calibration_wadi_split_a001`
- `paper_calibration_wadi_split_a005`

### Runs do estudo de robustez por dropout
- `paper_dropout_msl_r00`
- `paper_dropout_msl_r05`
- `paper_dropout_msl_r10`
- `paper_dropout_msl_r20`
- `paper_dropout_smap_r00`
- `paper_dropout_smap_r05`
- `paper_dropout_smap_r10`
- `paper_dropout_smap_r20`
- `paper_dropout_swat_r00`
- `paper_dropout_swat_r05`
- `paper_dropout_swat_r10`
- `paper_dropout_swat_r20`
- `paper_dropout_wadi_r00`
- `paper_dropout_wadi_r05`
- `paper_dropout_wadi_r10`
- `paper_dropout_wadi_r20`

### Runs do sweep WADI horizon/window
- `paper_wadi_full_manual_subsystem_h1_w256`
- `paper_wadi_full_manual_subsystem_h1_w64`
- `paper_wadi_full_manual_subsystem_h3_w128`
- `paper_wadi_full_manual_subsystem_h3_w256`
- `paper_wadi_full_manual_subsystem_h3_w64`
- `paper_wadi_full_manual_subsystem_h5_w128`
- `paper_wadi_full_manual_subsystem_h5_w256`
- `paper_wadi_full_manual_subsystem_h5_w64`
- `paper_wadi_pred_recon_gru_h1_w256`
- `paper_wadi_pred_recon_gru_h1_w64`
- `paper_wadi_pred_recon_gru_h3_w128`
- `paper_wadi_pred_recon_gru_h3_w256`
- `paper_wadi_pred_recon_gru_h3_w64`
- `paper_wadi_pred_recon_gru_h5_w128`
- `paper_wadi_pred_recon_gru_h5_w256`
- `paper_wadi_pred_recon_gru_h5_w64`
- `wadi_epic2_full_manual_subsystem`
- `wadi_epic2_pred_recon_gru`

### Runs herdadas do WADI EPIC2
- `wadi_epic2_full_corr_robust`
- `wadi_epic2_full_hierarchical`
- `wadi_epic2_full_manual_subsystem`
- `wadi_epic2_pred_only_tcn`
- `wadi_epic2_pred_recon_gru`
- `wadi_epic2_pred_recon_tcn`
- `wadi_epic2_recon_only_tcn`
- `wadi_full`

### Runs adicionais usadas para medir utilidade do cross por domínio
- `msl_full`
- `paper_cross_msl_pred_recon_tcn_seed42`
- `paper_cross_smap_pred_recon_tcn_seed42`
- `paper_cross_swat_pred_recon_tcn_seed42`
- `smap_full`
- `swat_full`
- `wadi_epic2_full_manual_subsystem`
- `wadi_epic2_pred_recon_tcn`

## Resumo Narrativo Final do Paper Suite
# Final Paper Experiment Report

## Cross-dataset low-FAR table
- Highest mean recall@FAR<=0.05 in the seeded main table: `SWaT / GRU Forecaster` = 0.6448 +/- 0.0082.
- Lowest operating FAR in the seeded main table: `SMAP / Temporal Autoencoder` = 0.0000 +/- 0.0000.

## Ranking inversion
- Figure: `reports/figures/paper_ranking_inversion.png`.
- Non-zero PR-AUC to low-FAR rank inversions: 7 model-dataset pairs.

## Calibration ablation
- Fixed threshold, split conformal, and rolling conformal were compared on the same checkpoints for target FAR budgets 0.01 and 0.05.
- Best empirical FAR control at target 0.01 on MSL: `rolling` with empirical FAR=0.0007, recall=0.0220, event-F1=0.1481.
- Best empirical FAR control at target 0.05 on MSL: `rolling` with empirical FAR=0.0004, recall=0.0300, event-F1=0.1633.
- Best empirical FAR control at target 0.01 on SMAP: `fixed` with empirical FAR=0.0001, recall=0.0010, event-F1=0.3093.
- Best empirical FAR control at target 0.05 on SMAP: `split` with empirical FAR=0.0001, recall=0.0005, event-F1=0.2540.
- Best empirical FAR control at target 0.01 on SWaT: `split` with empirical FAR=0.0143, recall=0.6066, event-F1=0.0033.
- Best empirical FAR control at target 0.05 on SWaT: `rolling` with empirical FAR=0.0808, recall=0.1438, event-F1=0.0004.
- Best empirical FAR control at target 0.01 on WADI: `rolling` with empirical FAR=0.0677, recall=0.0459, event-F1=0.0497.
- Best empirical FAR control at target 0.05 on WADI: `rolling` with empirical FAR=0.1610, recall=0.1091, event-F1=0.0402.

## WADI separability case study
- Best WADI case-study run by recall@FAR<=0.05: `wadi_epic2_full_manual_subsystem` = 0.1838, restricted_PR_AUC=0.1796.

## Cross utility by domain
- Largest positive delta from adding cross: WADI (+0.1748 recall@FAR<=0.05, +0.1738 restricted_PR_AUC).
- Largest negative delta from adding cross: SMAP (+0.0003 recall@FAR<=0.05, +0.0001 restricted_PR_AUC).

## Matched-FAR comparison
- Best matched-FAR event-F1 entry: `WADI / CMAD-LFA @ FAR=0.01` = 0.2623.

## Sensor dropout robustness
- Largest degradation in recall@FAR<=0.05 under channel dropout: `SWaT @ 20%` = -0.0224.

## WADI horizon/window sweep
- Sweep note: these runs used a reduced training budget and are intended as sensitivity analysis, not as a new main-table model selection protocol.
- Best WADI sweep configuration by restricted_PR_AUC: `full_manual_subsystem` with horizon=1, window=128, restricted_PR_AUC=0.1796, recall@FAR<=0.05=0.1838.

## Resumo Narrativo do WADI EPIC2
# WADI EPIC 2 Report

Validation note: WADI uses normal-only validation in this pipeline. Comparisons below are held-out test-set analyses across a predeclared experiment matrix, not validation-selected tuning.

## Main findings
- Baseline `wadi_full`: FAR=0.3964, recall=0.5595, event-F1=0.2932, recall@FAR<=0.05=0.0241, restricted_PR_AUC=0.0205.
- Best low-FAR ranking run: `wadi_epic2_full_manual_subsystem` with recall@FAR<=0.05=0.1838 and restricted_PR_AUC=0.1796.
- Strongest single component/run separability: run `wadi_epic2_full_manual_subsystem`, component `recon`, restricted_PR_AUC=0.1840, recall@FAR<=0.05=0.1890.
- No run reached operating FAR<=0.05 after conformal thresholding + selected smoothing. The best operating event-F1 overall was `wadi_epic2_recon_only_tcn` with FAR=0.4398 and event-F1=0.3083.
- In `wadi_epic2_full_manual_subsystem`, the gain came mostly from `recon/total`, not from `cross` alone: total recall@FAR<=0.05=0.1838 versus cross=0.0183.

## Artifacts
- Main comparison figure: `reports/figures/wadi_epic2_low_far_tradeoff.png`
- Score ablation table: `reports/tables/wadi_epic2_score_ablation.csv`
- Backbone benchmark table: `reports/tables/wadi_epic2_backbone_benchmark.csv`
- Grouping ablation table: `reports/tables/wadi_epic2_grouping_ablation.csv`
- Component separability table: `reports/tables/wadi_epic2_component_separability.csv`
- Event analysis table: `reports/tables/wadi_epic2_event_analysis.csv`

## Component observations
- `pred` best run `wadi_epic2_pred_recon_gru`: AUC=0.5440, KS=0.2956, overlap=0.7076, recall@FAR<=0.05=0.1838.
- `recon` best run `wadi_epic2_full_manual_subsystem`: AUC=0.5701, KS=0.3092, overlap=0.8259, recall@FAR<=0.05=0.1890.
- `cross` best run `wadi_epic2_full_corr_robust`: AUC=0.4963, KS=0.1521, overlap=0.8377, recall@FAR<=0.05=0.0183.
- `total` best run `wadi_epic2_full_manual_subsystem`: AUC=0.5956, KS=0.3078, overlap=0.8394, recall@FAR<=0.05=0.1838.

## Event-level observations
- Best component-level event analysis at FAR target 0.05 was `wadi_epic2_full_corr_robust` / `recon` with event-F1=0.4118, detected_events=7, missed_events=8.

## Experimento 1 — Tabela Principal Cross-Dataset em Regime Low-FAR
Este experimento comparou as três famílias principais de modelo em `SMAP`, `MSL`, `SWaT` e `WADI`, com três seeds por modelo. A tabela agregada abaixo é o resultado central do paper; em seguida vem o dump completo por run/seed.

Fonte: `reports/tables/paper_main_cross_dataset_low_far.csv` e `reports/tables/paper_main_seed_runs.csv`.

### Tabela agregada
| dataset | model_alias | model_display | count | far_mean | far_std | recall_at_far_0.01_mean | recall_at_far_0.01_std | recall_at_far_0.05_mean | recall_at_far_0.05_std | restricted_pr_auc_mean | restricted_pr_auc_std | event_f1_mean | event_f1_std | mean_time_to_detection_mean | mean_time_to_detection_std | pr_auc_mean | pr_auc_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMAP | gru_forecaster | GRU Forecaster | 3 | 0.000023 | 0.000013 | 0.004400 | 0.000630 | 0.031733 | 0.000243 | 0.002749 | 0.000030 | 0.295332 | 0.019614 | 110.431457 | 3.683455 | 0.106291 | 0.003706 |
| SMAP | temporal_autoencoder | Temporal Autoencoder | 3 | 0.000000 | 0.000000 | 0.034512 | 0.000496 | 0.058200 | 0.002865 | 0.020279 | 0.001065 | 0.000000 | 0.000000 | NaN | NaN | 0.128929 | 0.003046 |
| SMAP | cmad_full | CMAD-LFA | 3 | 0.000035 | 0.000027 | 0.004083 | 0.000589 | 0.032763 | 0.000244 | 0.002861 | 0.000048 | 0.195047 | 0.138592 | 400.858333 | 19.058333 | 0.105633 | 0.001382 |
| MSL | gru_forecaster | GRU Forecaster | 3 | 0.011655 | 0.003914 | 0.050734 | 0.009198 | 0.104859 | 0.002989 | 0.037354 | 0.004939 | 0.060123 | 0.008466 | 37.420462 | 2.440610 | 0.165463 | 0.006609 |
| MSL | temporal_autoencoder | Temporal Autoencoder | 3 | 0.013645 | 0.000525 | 0.067602 | 0.000458 | 0.106232 | 0.000000 | 0.043723 | 0.000075 | 0.315897 | 0.005802 | 14.814815 | 0.291630 | 0.157487 | 0.001618 |
| MSL | cmad_full | CMAD-LFA | 3 | 0.002557 | 0.000073 | 0.048330 | 0.001987 | 0.102927 | 0.001985 | 0.034257 | 0.001285 | 0.205430 | 0.026198 | 70.000000 | 9.899495 | 0.165279 | 0.001586 |
| SWaT | gru_forecaster | GRU Forecaster | 3 | 0.008180 | 0.001340 | 0.030721 | 0.002972 | 0.644844 | 0.008232 | 0.329846 | 0.018767 | 0.002992 | 0.000510 | 685.333333 | 484.606599 | 0.386342 | 0.015145 |
| SWaT | temporal_autoencoder | Temporal Autoencoder | 3 | 0.011577 | 0.001986 | 0.039551 | 0.002475 | 0.644416 | 0.012480 | 0.221216 | 0.042366 | 0.006379 | 0.000518 | 0.000000 | 0.000000 | 0.281018 | 0.033931 |
| SWaT | cmad_full | CMAD-LFA | 3 | 0.012732 | 0.001131 | 0.014744 | 0.000384 | 0.639443 | 0.009329 | 0.318109 | 0.008787 | 0.003345 | 0.000231 | 1027 | 0.000000 | 0.373822 | 0.008018 |
| WADI | gru_forecaster | GRU Forecaster | 3 | 0.479302 | 0.018486 | 0.024592 | 0.027833 | 0.086082 | 0.060924 | 0.081221 | 0.060570 | 0.205151 | 0.002148 | 465.622222 | 79.268084 | 0.952451 | 0.008742 |
| WADI | temporal_autoencoder | Temporal Autoencoder | 3 | 0.473055 | 0.007119 | 0.001778 | 0.002515 | 0.055320 | 0.072011 | 0.052183 | 0.069619 | 0.418869 | 0.064919 | 1891.875458 | 16.345385 | 0.941226 | 0.010802 |
| WADI | cmad_full | CMAD-LFA | 3 | 0.396445 | 0.000125 | 0.010504 | 0.000104 | 0.024080 | 0.004025 | 0.020587 | 0.003827 | 0.324090 | 0.063359 | 1907.992063 | 481.758469 | 0.938467 | 0.000834 |

### Resultados completos por run/seed
```csv
dataset,seed,run,model_alias,model_display,coverage_gap,ece,event_f1,event_precision,event_recall,f1,far,fpr,mean_time_to_detection,pr_auc,precision,recall,recall_at_far_0.001,recall_at_far_0.005,recall_at_far_0.01,recall_at_far_0.05,restricted_pr_auc,roc_auc
SMAP,42,paper_main_smap_gru_forecaster_seed42,gru_forecaster,GRU Forecaster,-0.0099597631929784,0.3829927158390899,0.3218390804597701,0.7,0.208955223880597,0.0018626054563383,4.023680702159107e-05,4.023680702159107e-05,110.64285714285714,0.1034845518127867,0.7727272727272727,0.0009324265028521,0.0,0.0,0.0048815269855199,0.031793915459997,0.0027910483329169,0.3973270509353104
SMAP,1337,paper_main_smap_gru_forecaster_seed1337,gru_forecaster,GRU Forecaster,-0.0099785403695884,0.3348511637887674,0.2891566265060241,0.75,0.1791044776119403,0.0016803652968036,2.145963041151524e-05,2.145963041151524e-05,114.83333333333331,0.1115272068328644,0.8518518518518519,0.0008410121398274,0.0,0.0,0.0035103115401491,0.0319950270586514,0.0027274017149444,0.4461612584111675
SMAP,2025,paper_main_smap_gru_forecaster_seed2025,gru_forecaster,GRU Forecaster,-0.0099919526385956,0.3488513297793583,0.275,0.8461538461538461,0.1641791044776119,0.0015344988217241,8.047361404318215e-06,8.047361404318215e-06,105.8181818181818,0.1038611925488394,0.9333333333333332,0.0007678806494076,0.0,0.0,0.0048083954951001,0.0314099751352932,0.0027278012677021,0.3950439641181671
SMAP,42,paper_main_smap_temporal_autoencoder_seed42,temporal_autoencoder,Temporal Autoencoder,-0.01,0.3721453498500002,0.0,0.0,0.0,0.0,0.0,0.0,,0.1266608554564392,0.0,0.0,0.0330371507971332,0.0330371507971332,0.0341706888986397,0.0543915459997074,0.0192957141174538,0.3673379670323571
SMAP,1337,paper_main_smap_temporal_autoencoder_seed1337,temporal_autoencoder,Temporal Autoencoder,-0.01,0.3598653952414725,0.0,0.0,0.0,0.0,0.0,0.0,,0.1268925385758877,0.0,0.0,0.0329091706888986,0.0329091706888986,0.0341524060260348,0.0589074155331285,0.0197833742678762,0.3701032814423219
SMAP,2025,paper_main_smap_temporal_autoencoder_seed2025,temporal_autoencoder,Temporal Autoencoder,-0.01,0.3589481758805893,0.0,0.0,0.0,0.0,0.0,0.0,,0.133234154833675,0.0,0.0,0.0330371507971332,0.0330371507971332,0.0352128126371215,0.0613024718443761,0.0217586345209318,0.4047186595685682
SMAP,42,smap_full,cmad_full,CMAD-LFA,-0.01,0.4046246829166344,0.0,0.0,0.0,0.0,0.0,0.0,,0.1042578362848414,0.0,0.0,0.0,0.0,0.0047352640046804,0.0328360391984788,0.0029003141345846,0.3821401356025163
SMAP,1337,paper_main_smap_cmad_full_seed1337,cmad_full,CMAD-LFA,-0.009932938654964,0.3800867551627146,0.3092783505154639,0.5,0.2238805970149253,0.0020081787644223,6.706134503598512e-05,6.706134503598512e-05,381.8,0.1051170465458423,0.6875,0.0010055579932719,0.0,0.0,0.004205060699137,0.0330188679245283,0.0028889505270881,0.3838126400794236
SMAP,2025,paper_main_smap_cmad_full_seed2025,cmad_full,CMAD-LFA,-0.0099624456467798,0.3862654441096962,0.2758620689655172,0.6,0.1791044776119403,0.0017166754935442,3.755435322015167e-05,3.755435322015167e-05,419.9166666666667,0.1075228327247955,0.7704918032786885,0.0008592950124323,0.0,0.0,0.0033091999414948,0.0324338160011701,0.002792653902956,0.4010216184988066
MSL,42,paper_main_msl_gru_forecaster_seed42,gru_forecaster,GRU Forecaster,0.0071641224272803,0.570650794750887,0.0481927710843373,0.0248667850799289,0.7777777777777778,0.1146550810638974,0.0171641224272803,0.0171641224272803,34.214285714285715,0.1747571969898529,0.3237582286056253,0.0696626319855781,0.0401751223280968,0.0560133917074427,0.0637393767705382,0.1089363893896471,0.0443158163318979,0.5623683219864957
MSL,1337,paper_main_msl_gru_forecaster_seed1337,gru_forecaster,GRU Forecaster,-0.0015698336750968,0.581674144885639,0.0669577874818049,0.0353302611367127,0.6388888888888888,0.0860264519838987,0.0084301663249031,0.0084301663249031,40.130434782608695,0.1616710419397381,0.4025834230355221,0.0481586402266288,0.0,0.0346381663662116,0.0444244141127993,0.1018542364151429,0.0333868899745035,0.542923844780792
MSL,2025,paper_main_msl_gru_forecaster_seed2025,gru_forecaster,GRU Forecaster,-0.0006280853649274,0.5775626576472859,0.0652173913043478,0.0342857142857142,0.6666666666666666,0.0926052332195676,0.0093719146350725,0.0093719146350725,37.91666666666666,0.1599615476043939,0.3974609375,0.0524079320113314,0.0,0.0343806335307751,0.0440381148596446,0.1037857326809168,0.0343589789301236,0.5369129898705511
MSL,42,paper_main_msl_temporal_autoencoder_seed42,temporal_autoencoder,Temporal Autoencoder,0.0034275081643502,0.4809480443556843,0.32,0.4444444444444444,0.25,0.1230335250081371,0.0134275081643502,0.0134275081643502,14.555555555555555,0.1597371816194968,0.3907649896623019,0.0730105588462528,0.0,0.05768735513778,0.0678599021375225,0.1062322946175637,0.0437797988926824,0.542158265007527
MSL,1337,paper_main_msl_temporal_autoencoder_seed1337,temporal_autoencoder,Temporal Autoencoder,0.0031389078757499,0.4813610426812719,0.32,0.4444444444444444,0.25,0.1210406008490257,0.0131389078757499,0.0131389078757499,15.22222222222222,0.1567198706818201,0.3912737508796622,0.071594128251352,0.0,0.0582024208086531,0.0669585372134947,0.1062322946175637,0.0437731350097635,0.5384785546068873
MSL,2025,paper_main_msl_temporal_autoencoder_seed2025,temporal_autoencoder,Temporal Autoencoder,0.0043692564745196,0.4778406514805683,0.3076923076923077,0.4,0.25,0.1234248788368336,0.0143692564745196,0.0143692564745196,14.666666666666666,0.1560026058622858,0.3772218564845292,0.0737831573525624,0.0,0.0583311872263713,0.0679886685552408,0.1062322946175637,0.0436171189616499,0.5369278859750145
MSL,42,msl_full,cmad_full,CMAD-LFA,-0.0074785448469659,0.5228179329877923,0.1851851851851852,0.2777777777777778,0.1388888888888889,0.0677222898903775,0.0025214551530341,0.0025214551530341,77.0,0.165707602448604,0.6261261261261262,0.035797064125676,0.0,0.0285861447334535,0.0491887715683749,0.1023693020860159,0.0342817236325873,0.5958348919380135
MSL,1337,paper_main_msl_cmad_full_seed1337,cmad_full,CMAD-LFA,-0.0073418394471026,0.5095820994794475,0.2424242424242424,0.2666666666666666,0.2222222222222222,0.0645868876431879,0.0026581605528973,0.0026581605528973,56.0,0.163158109414213,0.6022727272727273,0.0341231006953386,0.0,0.0281998454802987,0.0455833118722637,0.1008241050733968,0.0326704297739272,0.5918733046415116
MSL,2025,paper_main_msl_cmad_full_seed2025,cmad_full,CMAD-LFA,-0.0075089238247132,0.5277326285451066,0.1886792452830188,0.2941176470588235,0.1388888888888889,0.0698551782889132,0.0024910761752867,0.0024910761752867,77.0,0.1669706433142537,0.6363636363636364,0.0369559618851403,0.0,0.02884367756889,0.050218902910121,0.1055884625289724,0.0358175287432118,0.5958941477653272
SWaT,42,paper_main_swat_gru_forecaster_seed42,gru_forecaster,GRU Forecaster,-2.1065518358617117e-05,0.5736183251370879,0.0023148148148148,0.0011587485515643,1.0,0.6917785649559272,0.0099789344816413,0.0099789344816413,1026.0,0.4076382878414302,0.7905203454849262,0.6149649402244558,0.0,0.0257410153603925,0.032057267351385,0.6487065414401054,0.3551914046136623,0.8399481408384095
SWaT,1337,paper_main_swat_gru_forecaster_seed1337,gru_forecaster,GRU Forecaster,-0.0022049734354732,0.5725848762212487,0.0035460992907801,0.0017761989342806,1.0,0.0424422578645344,0.0077950265645267,0.0077950265645267,1030.0,0.3737154485453978,0.1610762548262548,0.024441149008623,0.0,0.0137859065194705,0.0266014902693103,0.652423060727559,0.3239945082626063,0.8380730863605952
SWaT,2025,paper_main_swat_gru_forecaster_seed2025,gru_forecaster,GRU Forecaster,-0.0032352667495535,0.5592236058392441,0.0031152647975077,0.0015600624024961,1.0,0.0552126585119515,0.0067647332504464,0.0067647332504464,0.0,0.3776730345444284,0.2220216606498194,0.0315263360246059,0.0,0.0312517163728236,0.0335035975174383,0.6334010728474396,0.3103530863794796,0.8379495369554479
SWaT,42,paper_main_swat_temporal_autoencoder_seed42,temporal_autoencoder,Temporal Autoencoder,-0.0007284812759044,0.3899158014999977,0.0069204152249134,0.0034722222222222,1.0,0.071656343901392,0.0092715187240955,0.0092715187240955,0.0,0.2540776416939962,0.2203261996794569,0.0427857417476794,0.0,0.0199373867193936,0.0417055711173358,0.6347009391992091,0.1938953084612877,0.8011625843846248
SWaT,1337,paper_main_swat_temporal_autoencoder_seed1337,temporal_autoencoder,Temporal Autoencoder,0.0041191664826189,0.3593180086454934,0.0065359477124183,0.0032786885245901,1.0,0.0678404599353215,0.0141191664826189,0.0141191664826189,0.0,0.3288771566239549,0.1578173064063127,0.0432068252137456,0.0,0.0218414163050841,0.0408634041852034,0.6620347485399388,0.2810561517988038,0.8156958308952439
SWaT,2025,paper_main_swat_temporal_autoencoder_seed2025,temporal_autoencoder,Temporal Autoencoder,0.0013410741732708,0.5305755564657747,0.0056818181818181,0.0028490028490028,1.0,0.0700295143547088,0.0113410741732708,0.0113410741732708,0.0,0.2600986342174928,0.1884476534296029,0.0430054374691052,0.0,0.01999231064975,0.0360850222441917,0.6365134289009722,0.1886970992406331,0.8310364293611545
SWaT,42,swat_full,cmad_full,CMAD-LFA,0.0020182201598916,0.4205863601366221,0.0030721966205837,0.0015384615384615,1.0,0.6694157655731362,0.0120182201598916,0.0120182201598916,1027.0,0.3732565861820011,0.7540889592365747,0.6018381208692627,0.0,0.0,0.01508577287124,0.6523681367972025,0.3193212721039615,0.8310720704946349
SWaT,1337,paper_main_swat_cmad_full_seed1337,cmad_full,CMAD-LFA,0.0043288126738409,0.4202784002794451,0.0033277870216306,0.0016666666666666,1.0,0.6591469722288533,0.0143288126738409,0.0143288126738409,1027.0,0.3642968682834008,0.7216378089948818,0.6066165028102745,0.0,0.0,0.0142069899855366,0.6306914922831878,0.3067917882568566,0.8278218994817244
SWaT,2025,paper_main_swat_cmad_full_seed2025,cmad_full,CMAD-LFA,0.0018500547658633,0.4231677914403966,0.0036363636363636,0.0018214936247723,1.0,0.6725919591134459,0.0118500547658633,0.0118500547658633,1027.0,0.3839136061034136,0.7575799275262602,0.604749089178155,0.0,0.0,0.0149393090569561,0.6352684864795591,0.328213107409213,0.8281426201148822
WADI,42,paper_main_wadi_gru_forecaster_seed42,gru_forecaster,GRU Forecaster,0.4544682770371855,0.2096121383983902,0.2077922077922077,0.1159420289855072,1.0,0.7051640685756735,0.4644682770371855,0.4644682770371855,542.7333333333333,0.963070108093895,0.9516091978028864,0.5601086682606318,0.0159437481944965,0.0478189517938253,0.0635045514053731,0.1569666312224564,0.1527719963396432,0.6012376053384773
WADI,1337,paper_main_wadi_gru_forecaster_seed1337,gru_forecaster,GRU Forecaster,0.4953623333667435,0.1796931607776563,0.2051282051282051,0.1142857142857142,1.0,0.7028249723534734,0.5053623333667435,0.5053623333667435,356.6,0.9416591521414724,0.9474381026843888,0.5586028015267644,0.0,0.0,0.0,0.0082238762853648,0.0046614598299533,0.5295479479259761
WADI,2025,paper_main_wadi_gru_forecaster_seed2025,gru_forecaster,GRU Forecaster,0.4580765761250877,0.2002835721835054,0.2025316455696202,0.1126760563380281,1.0,0.7043691650281008,0.4680765761250877,0.4680765761250877,497.53333333333336,0.9526235119204846,0.951180756646003,0.5592543193789683,0.0052797531607835,0.0052797531607835,0.0102706257644578,0.0930564177581639,0.0862299841938746,0.5291010689207758
WADI,42,paper_main_wadi_temporal_autoencoder_seed42,temporal_autoencoder,Temporal Autoencoder,0.4534659717349905,0.2033722247963864,0.4457142857142857,0.3,0.8666666666666667,0.7079010467545205,0.4634659717349905,0.4634659717349905,1878.2307692307693,0.954951743021991,0.9519803933786112,0.563440014259636,0.0,0.0,0.0,0.1570280951707776,0.150578806501865,0.5449809363776432
WADI,1337,paper_main_wadi_temporal_autoencoder_seed1337,temporal_autoencoder,Temporal Autoencoder,0.4651929437706725,0.2043650886438117,0.4814814814814814,0.3333333333333333,0.8666666666666667,0.7068177868741673,0.4751929437706725,0.4751929437706725,1882.5384615384612,0.9401709236527784,0.9507469509027822,0.562499615850323,0.0,0.0,0.0,0.0,0.0,0.5154975539359992
WADI,2025,paper_main_wadi_temporal_autoencoder_seed2025,temporal_autoencoder,Temporal Autoencoder,0.4705051618723063,0.1984771305219442,0.3294117647058824,0.2,0.9333333333333332,0.7098461360704038,0.4805051618723063,0.4805051618723063,1914.857142857143,0.9285561454247198,0.950550810743904,0.5664148693583778,0.0053350707142725,0.0053350707142725,0.0053350707142725,0.0089307116910576,0.0059700984547651,0.471984966456674
WADI,42,wadi_full,cmad_full,CMAD-LFA,0.3864117470181417,0.2529130762241981,0.2932330827067669,0.1764705882352941,0.8666666666666667,0.7065648902359045,0.3964117470181417,0.3964117470181417,2014.0,0.9392749520855026,0.9583649149402056,0.5595493463309096,0.0052858995556156,0.0052858995556156,0.0103566752921074,0.0240877213470438,0.0205349397960263,0.508026179778079
WADI,1337,paper_main_wadi_cmad_full_seed1337,cmad_full,CMAD-LFA,0.3863115164879222,0.2574803662650893,0.4123711340206185,0.2777777777777778,0.8,0.7045416561400781,0.3963115164879222,0.3963115164879222,2437.833333333333,0.937318631804768,0.9581976572081023,0.5570723492135687,0.0052858995556156,0.0105717991112313,0.0105717991112313,0.0191460199020264,0.0159268374382081,0.5023947914736799
WADI,2025,paper_main_wadi_cmad_full_seed2025,cmad_full,CMAD-LFA,0.3866122080785807,0.2524670887391246,0.2666666666666666,0.1555555555555555,0.9333333333333332,0.7057759139534432,0.3966122080785807,0.3966122080785807,1272.142857142857,0.9388086741320656,0.958276218393471,0.5585905087371003,0.0052858995556156,0.0105840919008955,0.0105840919008955,0.0290048372127328,0.0253005117505354,0.4923808172750872
```

## Experimento 2 — Figura de Inversão de Ranking
Este experimento não gerou novos treinamentos; ele reorganiza os modelos da tabela principal por `PR-AUC`, `recall@FAR<=0.05` e `restricted_PR_AUC` para mostrar explicitamente as inversões de ranking.

Fonte: `reports/tables/paper_ranking_inversion_ranks.csv` e figura `reports/figures/paper_ranking_inversion.png`.

| dataset | model_alias | model_display | rank_pr_auc | rank_recall_at_far_0.05 | rank_restricted_pr_auc | delta_pr_to_low_far | delta_pr_to_restricted_pr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SMAP | gru_forecaster | GRU Forecaster | 2 | 3 | 3 | -1 | -1 |
| SMAP | temporal_autoencoder | Temporal Autoencoder | 1 | 1 | 1 | 0 | 0 |
| SMAP | cmad_full | CMAD-LFA | 3 | 2 | 2 | 1 | 1 |
| MSL | gru_forecaster | GRU Forecaster | 1 | 2 | 2 | -1 | -1 |
| MSL | temporal_autoencoder | Temporal Autoencoder | 3 | 1 | 1 | 2 | 2 |
| MSL | cmad_full | CMAD-LFA | 2 | 3 | 3 | -1 | -1 |
| SWaT | gru_forecaster | GRU Forecaster | 1 | 1 | 1 | 0 | 0 |
| SWaT | temporal_autoencoder | Temporal Autoencoder | 3 | 2 | 3 | 1 | 0 |
| SWaT | cmad_full | CMAD-LFA | 2 | 3 | 2 | -1 | 0 |
| WADI | gru_forecaster | GRU Forecaster | 1 | 1 | 1 | 0 | 0 |
| WADI | temporal_autoencoder | Temporal Autoencoder | 2 | 2 | 2 | 0 | 0 |
| WADI | cmad_full | CMAD-LFA | 3 | 3 | 3 | 0 | 0 |

## Experimento 3 — Ablação de Calibração no Mesmo Checkpoint
Aqui o backbone e o score foram mantidos fixos. A única variação foi a regra de calibração (`fixed`, `split`, `rolling`) para alvos de FAR `0.01` e `0.05`.

Fonte: `reports/tables/paper_calibration_ablation.csv`.

| dataset | run | method | target_far | empirical_far | coverage_gap | recall | event_f1 | mean_time_to_detection |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMAP | paper_calibration_smap_fixed_a001 | fixed | 0.010000 | 0.000067 | -0.009933 | 0.001006 | 0.309278 | 381.800000 |
| SMAP | paper_calibration_smap_split_a001 | split | 0.010000 | 0.000067 | -0.009933 | 0.001006 | 0.309278 | 381.800000 |
| SMAP | paper_calibration_smap_rolling_a001 | rolling | 0.010000 | 0.021892 | 0.011892 | 0.010202 | 0.222222 | 632.555556 |
| SMAP | paper_calibration_smap_fixed_a005 | fixed | 0.050000 | 0.000150 | -0.049850 | 0.000494 | 0.251969 | 255.750000 |
| SMAP | paper_calibration_smap_split_a005 | split | 0.050000 | 0.000148 | -0.049852 | 0.000494 | 0.253968 | 255.750000 |
| SMAP | paper_calibration_smap_rolling_a005 | rolling | 0.050000 | 0.027501 | -0.022499 | 0.053258 | 0.145278 | 215.800000 |
| MSL | paper_calibration_msl_fixed_a001 | fixed | 0.010000 | 0.002658 | -0.007342 | 0.035024 | 0.242424 | 55.500000 |
| MSL | paper_calibration_msl_split_a001 | split | 0.010000 | 0.002658 | -0.007342 | 0.034123 | 0.242424 | 56.000000 |
| MSL | paper_calibration_msl_rolling_a001 | rolling | 0.010000 | 0.000668 | -0.009332 | 0.022019 | 0.148148 | 35.250000 |
| MSL | paper_calibration_msl_fixed_a005 | fixed | 0.050000 | 0.002370 | -0.047630 | 0.032063 | 0.170213 | 17.750000 |
| MSL | paper_calibration_msl_split_a005 | split | 0.050000 | 0.002370 | -0.047630 | 0.032063 | 0.170213 | 17.750000 |
| MSL | paper_calibration_msl_rolling_a005 | rolling | 0.050000 | 0.000365 | -0.049635 | 0.030003 | 0.163265 | 18.500000 |
| SWaT | paper_calibration_swat_fixed_a001 | fixed | 0.010000 | 0.014347 | 0.004347 | 0.606671 | 0.003322 | 1027 |
| SWaT | paper_calibration_swat_split_a001 | split | 0.010000 | 0.014329 | 0.004329 | 0.606617 | 0.003328 | 1027 |
| SWaT | paper_calibration_swat_rolling_a001 | rolling | 0.010000 | 0.015124 | 0.005124 | 0.045733 | 0.000903 | 0.000000 |
| SWaT | paper_calibration_swat_fixed_a005 | fixed | 0.050000 | 0.136807 | 0.086807 | 0.691987 | 0.004556 | 0.000000 |
| SWaT | paper_calibration_swat_split_a005 | split | 0.050000 | 0.136782 | 0.086782 | 0.691932 | 0.004556 | 0.000000 |
| SWaT | paper_calibration_swat_rolling_a005 | rolling | 0.050000 | 0.080761 | 0.030761 | 0.143827 | 0.000416 | 0.000000 |
| WADI | paper_calibration_wadi_fixed_a001 | fixed | 0.010000 | 0.396312 | 0.386312 | 0.557072 | 0.412371 | 2437.833333 |
| WADI | paper_calibration_wadi_split_a001 | split | 0.010000 | 0.396312 | 0.386312 | 0.557072 | 0.412371 | 2437.833333 |
| WADI | paper_calibration_wadi_rolling_a001 | rolling | 0.010000 | 0.067656 | 0.057656 | 0.045932 | 0.049713 | 374.692308 |
| WADI | paper_calibration_wadi_fixed_a005 | fixed | 0.050000 | 0.454946 | 0.404946 | 0.567325 | 0.329412 | 659.285714 |
| WADI | paper_calibration_wadi_split_a005 | split | 0.050000 | 0.454846 | 0.404846 | 0.567318 | 0.329412 | 659.285714 |
| WADI | paper_calibration_wadi_rolling_a005 | rolling | 0.050000 | 0.160970 | 0.110970 | 0.109142 | 0.040185 | 247.307692 |

## Experimento 4 — Estudo de Caso WADI Focado em Separabilidade
Este experimento consolida as runs que justificaram a mudança de foco de calibrador para separabilidade em `WADI`. Primeiro vem a tabela resumida usada no texto final; depois, os resultados completos das runs do pacote `WADI EPIC2`, a separabilidade por componente e a análise por evento.

Fontes: `reports/tables/paper_wadi_case_study.csv`, `reports/tables/paper_wadi_case_study_components.csv`, `reports/tables/wadi_epic2_run_metrics.csv`, `reports/tables/wadi_epic2_component_separability.csv`, `reports/tables/wadi_epic2_event_analysis.csv`.

### Estudo de caso WADI usado no paper final
| run | backbone | group_strategy | pred_score_weight | recon_score_weight | cross_score_weight | far | recall | event_f1 | pr_auc | recall_at_far_0.05 | restricted_pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wadi_full | tcn | manual | 1.000000 | 1.000000 | 1.000000 | 0.396412 | 0.559549 | 0.293233 | 0.939275 | 0.024088 | 0.020535 |
| wadi_epic2_pred_only_tcn | tcn | manual | 1.000000 | 0.000000 | 0.000000 | 0.397013 | 0.557208 | 0.203046 | 0.942166 | 0.024045 | 0.020494 |
| wadi_epic2_recon_only_tcn | tcn | manual | 0.000000 | 1.000000 | 0.000000 | 0.439812 | 0.567601 | 0.308300 | 0.936090 | 0.019134 | 0.015822 |
| wadi_epic2_pred_recon_tcn | tcn | manual | 1.000000 | 1.000000 | 0.000000 | 0.397013 | 0.558922 | 0.266667 | 0.933632 | 0.008968 | 0.005783 |
| wadi_epic2_pred_recon_gru | gru | manual | 1.000000 | 1.000000 | 0.000000 | 0.445324 | 0.557927 | 0.224000 | 0.957870 | 0.103653 | 0.098457 |
| wadi_epic2_full_manual_subsystem | tcn | manual_subsystem | 1.000000 | 1.000000 | 1.000000 | 0.396412 | 0.559543 | 0.300578 | 0.963782 | 0.183789 | 0.179610 |

### Componentes do estudo de caso WADI
| run | component | ks_distance | overlap_coefficient | score_mean_normal | score_mean_anomaly | roc_auc | pr_auc | recall_at_far_0.001 | recall_at_far_0.005 | recall_at_far_0.01 | recall_at_far_0.05 | restricted_pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wadi_full | total | 0.163230 | 0.990031 | 41245878.263519 | 71380220.353038 | 0.508026 | 0.939275 | 0.005286 | 0.005286 | 0.010357 | 0.024088 | 0.020535 |
| wadi_full | pred | 0.183380 | 0.996728 | 64066477.682050 | 92111983.832866 | 0.508281 | 0.937254 | 0.000000 | 0.005058 | 0.015440 | 0.023836 | 0.020077 |
| wadi_full | recon | 0.203294 | 0.738693 | 59669168.924785 | 122027307.663675 | 0.494016 | 0.937190 | 0.005329 | 0.005329 | 0.010332 | 0.019115 | 0.015782 |
| wadi_full | cross | 0.257446 | 0.837662 | 1988.183722 | 1369.562574 | 0.546670 | 0.937062 | 0.010658 | 0.010658 | 0.010658 | 0.018322 | 0.014915 |
| wadi_epic2_pred_only_tcn | total | 0.168950 | 0.999270 | 6234207.291560 | 10728967.431806 | 0.567687 | 0.942166 | 0.000000 | 0.010541 | 0.015495 | 0.024045 | 0.020494 |
| wadi_epic2_pred_only_tcn | pred | 0.168950 | 0.999270 | 6234207.291560 | 10728967.431806 | 0.567687 | 0.942166 | 0.000000 | 0.010541 | 0.015495 | 0.024045 | 0.020494 |
| wadi_epic2_pred_only_tcn | recon | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.942221 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| wadi_epic2_pred_only_tcn | cross | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.942221 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| wadi_epic2_recon_only_tcn | total | 0.182113 | 0.838449 | 71371983.431223 | 145307055.137449 | 0.481710 | 0.936090 | 0.005304 | 0.005304 | 0.010332 | 0.019134 | 0.015822 |
| wadi_epic2_recon_only_tcn | pred | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.942221 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| wadi_epic2_recon_only_tcn | recon | 0.182113 | 0.838449 | 71371983.431223 | 145307055.137449 | 0.481710 | 0.936090 | 0.005304 | 0.005304 | 0.010332 | 0.019134 | 0.015822 |
| wadi_epic2_recon_only_tcn | cross | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.942221 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| wadi_epic2_pred_recon_tcn | total | 0.189098 | 0.720240 | 102249847.143350 | 125790898.426521 | 0.504743 | 0.933632 | 0.000000 | 0.000000 | 0.004794 | 0.008968 | 0.005783 |
| wadi_epic2_pred_recon_tcn | pred | 0.161358 | 0.998758 | 62850250.568194 | 65188047.486294 | 0.504458 | 0.936976 | 0.000000 | 0.005040 | 0.010301 | 0.023774 | 0.019887 |
| wadi_epic2_pred_recon_tcn | recon | 0.203337 | 0.712974 | 141649443.718505 | 186393749.366748 | 0.493280 | 0.932206 | 0.000000 | 0.000000 | 0.000000 | 0.008783 | 0.005553 |
| wadi_epic2_pred_recon_tcn | cross | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.942221 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| wadi_epic2_pred_recon_gru | total | 0.297193 | 0.702565 | 942003486.505598 | 1845002811.430876 | 0.551287 | 0.957870 | 0.010621 | 0.015833 | 0.026190 | 0.103653 | 0.098457 |
| wadi_epic2_pred_recon_gru | pred | 0.295633 | 0.707633 | 1138301633.727569 | 2280616482.573147 | 0.544028 | 0.959450 | 0.010621 | 0.026423 | 0.042232 | 0.183802 | 0.179041 |
| wadi_epic2_pred_recon_gru | recon | 0.300282 | 0.703272 | 745705339.283628 | 1409389140.288604 | 0.559226 | 0.958297 | 0.010664 | 0.021045 | 0.031414 | 0.119572 | 0.113401 |
| wadi_epic2_pred_recon_gru | cross | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.942221 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| wadi_epic2_full_manual_subsystem | total | 0.307844 | 0.839371 | 60117850.762516 | 99132946.865266 | 0.595556 | 0.963782 | 0.005274 | 0.042422 | 0.090063 | 0.183789 | 0.179610 |
| wadi_epic2_full_manual_subsystem | pred | 0.161509 | 0.996728 | 53215494.475707 | 76268461.398398 | 0.507568 | 0.937124 | 0.000000 | 0.005058 | 0.015446 | 0.023848 | 0.020089 |
| wadi_epic2_full_manual_subsystem | recon | 0.309174 | 0.825880 | 127135113.410389 | 221128349.096655 | 0.570070 | 0.961824 | 0.005335 | 0.042404 | 0.052773 | 0.188989 | 0.183956 |
| wadi_epic2_full_manual_subsystem | cross | 0.231716 | 0.837662 | 2944.401452 | 2030.100745 | 0.559195 | 0.936499 | 0.010670 | 0.010670 | 0.010670 | 0.018322 | 0.014827 |

### Runs completas do WADI EPIC2
```csv
run,family,backbone,group_strategy,window_size,horizon,pred_score_weight,recon_score_weight,cross_score_weight,pred_loss_weight,recon_loss_weight,cross_loss_weight,smoothing_method,smoothing_config,coverage_gap,ece,event_f1,event_precision,event_recall,f1,far,fpr,mean_time_to_detection,pr_auc,precision,recall,recall_at_far_0.001,recall_at_far_0.005,recall_at_far_0.01,recall_at_far_0.05,restricted_pr_auc,roc_auc
wadi_full,baseline,tcn,manual,128,1,1.0,1.0,1.0,1.0,1.0,0.5,kofn,"{""k"": 5, ""method"": ""kofn"", ""n"": 5}",0.3864117470181417,0.2529130762241981,0.2932330827067669,0.1764705882352941,0.8666666666666667,0.7065648902359045,0.3964117470181417,0.3964117470181417,2014.0,0.9392749520855026,0.9583649149402056,0.5595493463309096,0.0052858995556156,0.0052858995556156,0.0103566752921074,0.0240877213470438,0.0205349397960263,0.508026179778079
wadi_epic2_pred_only_tcn,score_ablation,tcn,manual,128,1,1.0,0.0,0.0,1.0,0.0,0.0,kofn,"{""k"": 5, ""method"": ""kofn"", ""n"": 5}",0.3870131301994587,0.1981603003302247,0.2030456852791878,0.1162790697674418,0.8,0.7046332496482897,0.3970131301994588,0.3970131301994588,386.3333333333333,0.9421660794028104,0.9581364871006268,0.5572075698998752,0.0,0.0105410671370707,0.0154950613717523,0.0240446965832191,0.020494415637507,0.5676871059384758
wadi_epic2_recon_only_tcn,score_ablation,tcn,manual,128,1,0.0,1.0,0.0,0.0,1.0,0.0,kofn,"{""k"": 5, ""method"": ""kofn"", ""n"": 5}",0.4298115666031873,0.195224198802196,0.308300395256917,0.1875,0.8666666666666667,0.7119168028616362,0.4398115666031873,0.4398115666031873,330.3076923076923,0.9360904180947398,0.954638962112989,0.5676011235609754,0.0053043387401119,0.0053043387401119,0.0103320897127789,0.0191337271123622,0.0158222510590056,0.48171049072159
wadi_epic2_pred_recon_tcn,score_ablation,tcn,manual,128,1,1.0,1.0,0.0,1.0,1.0,0.0,kofn,"{""k"": 5, ""method"": ""kofn"", ""n"": 5}",0.3870131301994587,0.192802421551308,0.2666666666666666,0.1555555555555555,0.9333333333333332,0.7060362665134534,0.3970131301994588,0.3970131301994588,1272.357142857143,0.9336320021518952,0.9582595683695836,0.5589224140580342,0.0,0.0,0.0047941879690467,0.0089675900600502,0.0057829591429874,0.5047427620439184
wadi_epic2_pred_recon_gru,backbone,gru,manual,128,1,1.0,1.0,0.0,1.0,1.0,0.0,kofn,"{""k"": 5, ""method"": ""kofn"", ""n"": 5}",0.4353242457652601,0.2014326456719102,0.2239999999999999,0.1272727272727272,0.9333333333333332,0.7039040296534103,0.4453242457652601,0.4453242457652601,761.5,0.9578699857807792,0.953337674340447,0.5579266980952322,0.0106209702698881,0.0158331130875185,0.0261897883796259,0.1036528024487237,0.0984568183550445,0.5512869927021322
wadi_epic2_full_manual_subsystem,grouping,tcn,manual_subsystem,128,1,1.0,1.0,1.0,1.0,1.0,0.5,kofn,"{""k"": 5, ""method"": ""kofn"", ""n"": 5}",0.3864117470181417,0.19586755446288,0.3005780346820809,0.1818181818181818,0.8666666666666667,0.7065598708515725,0.3964117470181417,0.3964117470181417,2014.0,0.9637823345201756,0.9583644766346284,0.5595431999360775,0.0052736067659514,0.0424224171312316,0.0900631234749257,0.1837894982697898,0.1796099705061337,0.5955556868549743
wadi_epic2_full_corr_robust,grouping,tcn,correlation_robust,128,1,1.0,1.0,1.0,1.0,1.0,0.5,kofn,"{""k"": 5, ""method"": ""kofn"", ""n"": 5}",0.3865119775483612,0.1822873026450032,0.308300395256917,0.1875,0.8666666666666667,0.7053262068644055,0.3965119775483612,0.3965119775483612,2014.0,0.9354870741566268,0.9582466991039296,0.5580373332022103,0.0,0.0,0.0,0.0139523162688924,0.010124868991388,0.5034603472877937
wadi_epic2_full_hierarchical,grouping,tcn,hierarchical,128,1,1.0,1.0,1.0,1.0,1.0,0.5,kofn,"{""k"": 5, ""method"": ""kofn"", ""n"": 5}",0.3865119775483612,0.1194517586363013,0.3076923076923076,0.1842105263157894,0.9333333333333332,0.706798015030826,0.3965119775483612,0.3965119775483612,1884.5,0.9397224693397233,0.9583754208754208,0.5598382268880189,0.0052858995556156,0.0052858995556156,0.0103566752921074,0.0240754285573796,0.020522700152767,0.5147273075356922
```

### Separabilidade por componente no WADI EPIC2
| run | component | ks_distance | overlap_coefficient | score_mean_normal | score_mean_anomaly | roc_auc | pr_auc | recall_at_far_0.001 | recall_at_far_0.005 | recall_at_far_0.01 | recall_at_far_0.05 | restricted_pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wadi_full | total | 0.163230 | 0.990031 | 41245878.263519 | 71380220.353038 | 0.508026 | 0.939275 | 0.005286 | 0.005286 | 0.010357 | 0.024088 | 0.020535 |
| wadi_full | pred | 0.183380 | 0.996728 | 64066477.682050 | 92111983.832866 | 0.508281 | 0.937254 | 0.000000 | 0.005058 | 0.015440 | 0.023836 | 0.020077 |
| wadi_full | recon | 0.203294 | 0.738693 | 59669168.924785 | 122027307.663675 | 0.494016 | 0.937190 | 0.005329 | 0.005329 | 0.010332 | 0.019115 | 0.015782 |
| wadi_full | cross | 0.257446 | 0.837662 | 1988.183722 | 1369.562574 | 0.546670 | 0.937062 | 0.010658 | 0.010658 | 0.010658 | 0.018322 | 0.014915 |
| wadi_epic2_pred_only_tcn | total | 0.168950 | 0.999270 | 6234207.291560 | 10728967.431806 | 0.567687 | 0.942166 | 0.000000 | 0.010541 | 0.015495 | 0.024045 | 0.020494 |
| wadi_epic2_pred_only_tcn | pred | 0.168950 | 0.999270 | 6234207.291560 | 10728967.431806 | 0.567687 | 0.942166 | 0.000000 | 0.010541 | 0.015495 | 0.024045 | 0.020494 |
| wadi_epic2_pred_only_tcn | recon | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.942221 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| wadi_epic2_pred_only_tcn | cross | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.942221 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| wadi_epic2_recon_only_tcn | total | 0.182113 | 0.838449 | 71371983.431223 | 145307055.137449 | 0.481710 | 0.936090 | 0.005304 | 0.005304 | 0.010332 | 0.019134 | 0.015822 |
| wadi_epic2_recon_only_tcn | pred | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.942221 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| wadi_epic2_recon_only_tcn | recon | 0.182113 | 0.838449 | 71371983.431223 | 145307055.137449 | 0.481710 | 0.936090 | 0.005304 | 0.005304 | 0.010332 | 0.019134 | 0.015822 |
| wadi_epic2_recon_only_tcn | cross | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.942221 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| wadi_epic2_pred_recon_tcn | total | 0.189098 | 0.720240 | 102249847.143350 | 125790898.426521 | 0.504743 | 0.933632 | 0.000000 | 0.000000 | 0.004794 | 0.008968 | 0.005783 |
| wadi_epic2_pred_recon_tcn | pred | 0.161358 | 0.998758 | 62850250.568194 | 65188047.486294 | 0.504458 | 0.936976 | 0.000000 | 0.005040 | 0.010301 | 0.023774 | 0.019887 |
| wadi_epic2_pred_recon_tcn | recon | 0.203337 | 0.712974 | 141649443.718505 | 186393749.366748 | 0.493280 | 0.932206 | 0.000000 | 0.000000 | 0.000000 | 0.008783 | 0.005553 |
| wadi_epic2_pred_recon_tcn | cross | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.942221 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| wadi_epic2_pred_recon_gru | total | 0.297193 | 0.702565 | 942003486.505598 | 1845002811.430876 | 0.551287 | 0.957870 | 0.010621 | 0.015833 | 0.026190 | 0.103653 | 0.098457 |
| wadi_epic2_pred_recon_gru | pred | 0.295633 | 0.707633 | 1138301633.727569 | 2280616482.573147 | 0.544028 | 0.959450 | 0.010621 | 0.026423 | 0.042232 | 0.183802 | 0.179041 |
| wadi_epic2_pred_recon_gru | recon | 0.300282 | 0.703272 | 745705339.283628 | 1409389140.288604 | 0.559226 | 0.958297 | 0.010664 | 0.021045 | 0.031414 | 0.119572 | 0.113401 |
| wadi_epic2_pred_recon_gru | cross | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.500000 | 0.942221 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| wadi_epic2_full_manual_subsystem | total | 0.307844 | 0.839371 | 60117850.762516 | 99132946.865266 | 0.595556 | 0.963782 | 0.005274 | 0.042422 | 0.090063 | 0.183789 | 0.179610 |
| wadi_epic2_full_manual_subsystem | pred | 0.161509 | 0.996728 | 53215494.475707 | 76268461.398398 | 0.507568 | 0.937124 | 0.000000 | 0.005058 | 0.015446 | 0.023848 | 0.020089 |
| wadi_epic2_full_manual_subsystem | recon | 0.309174 | 0.825880 | 127135113.410389 | 221128349.096655 | 0.570070 | 0.961824 | 0.005335 | 0.042404 | 0.052773 | 0.188989 | 0.183956 |
| wadi_epic2_full_manual_subsystem | cross | 0.231716 | 0.837662 | 2944.401452 | 2030.100745 | 0.559195 | 0.936499 | 0.010670 | 0.010670 | 0.010670 | 0.018322 | 0.014827 |
| wadi_epic2_full_corr_robust | total | 0.162946 | 0.876971 | 44412122.692336 | 53305545.964785 | 0.503460 | 0.935487 | 0.000000 | 0.000000 | 0.000000 | 0.013952 | 0.010125 |
| wadi_epic2_full_corr_robust | pred | 0.180550 | 0.997280 | 73561410.391348 | 76163788.387705 | 0.506499 | 0.937076 | 0.000000 | 0.005046 | 0.015427 | 0.023854 | 0.020100 |
| wadi_epic2_full_corr_robust | recon | 0.203270 | 0.712774 | 59659028.384835 | 83741875.213598 | 0.492164 | 0.932200 | 0.000000 | 0.000000 | 0.000000 | 0.008666 | 0.005324 |
| wadi_epic2_full_corr_robust | cross | 0.152104 | 0.837662 | 15929.300825 | 10974.293053 | 0.496319 | 0.932849 | 0.010670 | 0.010670 | 0.010670 | 0.018316 | 0.015069 |
| wadi_epic2_full_hierarchical | total | 0.163269 | 0.990166 | 41573023.097581 | 72419070.182088 | 0.514727 | 0.939722 | 0.005286 | 0.005286 | 0.010357 | 0.024075 | 0.020523 |
| wadi_epic2_full_hierarchical | pred | 0.164550 | 0.996728 | 65102178.370261 | 94197580.487845 | 0.508600 | 0.937249 | 0.000000 | 0.005065 | 0.015452 | 0.023836 | 0.020075 |
| wadi_epic2_full_hierarchical | recon | 0.203243 | 0.832894 | 59613923.221704 | 123057583.935573 | 0.495421 | 0.937282 | 0.005298 | 0.005298 | 0.010320 | 0.019097 | 0.015753 |
| wadi_epic2_full_hierarchical | cross | 0.238906 | 0.837626 | 2967.700777 | 2046.122848 | 0.567355 | 0.937609 | 0.010560 | 0.010560 | 0.010560 | 0.018310 | 0.014792 |

### Análise por evento no WADI EPIC2
| run | component | threshold_far_target | threshold | detected_event_count | missed_event_count | false_positive_segment_count | largest_false_positive_duration | event_precision | event_recall | event_f1 | mean_time_to_detection |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wadi_full | total | 0.050000 | 86189475.124146 | 12 | 3 | 17 | 77.000000 | 0.074534 | 0.800000 | 0.136364 | 3117.333333 |
| wadi_full | pred | 0.050000 | 105618494.236949 | 12 | 3 | 17 | 70.000000 | 0.080000 | 0.800000 | 0.145455 | 2934.416667 |
| wadi_full | recon | 0.050000 | 153097105.895818 | 8 | 7 | 4 | 66.000000 | 0.242424 | 0.533333 | 0.333333 | 1884.750000 |
| wadi_full | cross | 0.050000 | 23131.100998 | 7 | 8 | 4 | 123.000000 | 0.259259 | 0.466667 | 0.333333 | 5539.285714 |
| wadi_epic2_pred_only_tcn | total | 0.050000 | 12365114.235931 | 12 | 3 | 18 | 80.000000 | 0.077419 | 0.800000 | 0.141176 | 2933.166667 |
| wadi_epic2_pred_only_tcn | pred | 0.050000 | 12365114.235931 | 12 | 3 | 18 | 80.000000 | 0.077419 | 0.800000 | 0.141176 | 2933.166667 |
| wadi_epic2_pred_only_tcn | recon | 0.050000 | 0.000000 | 0 | 15 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | NaN |
| wadi_epic2_pred_only_tcn | cross | 0.050000 | 0.000000 | 0 | 15 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | NaN |
| wadi_epic2_recon_only_tcn | total | 0.050000 | 183149311.368939 | 8 | 7 | 4 | 66.000000 | 0.242424 | 0.533333 | 0.333333 | 1884.750000 |
| wadi_epic2_recon_only_tcn | pred | 0.050000 | 0.000000 | 0 | 15 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | NaN |
| wadi_epic2_recon_only_tcn | recon | 0.050000 | 183149311.368939 | 8 | 7 | 4 | 66.000000 | 0.242424 | 0.533333 | 0.333333 | 1884.750000 |
| wadi_epic2_recon_only_tcn | cross | 0.050000 | 0.000000 | 0 | 15 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | NaN |
| wadi_epic2_pred_recon_tcn | total | 0.050000 | 250751360.286017 | 11 | 4 | 11 | 43.000000 | 0.080292 | 0.733333 | 0.144737 | 3401.272727 |
| wadi_epic2_pred_recon_tcn | pred | 0.050000 | 103231165.802402 | 12 | 3 | 20 | 70.000000 | 0.067039 | 0.800000 | 0.123711 | 2933.166667 |
| wadi_epic2_pred_recon_tcn | recon | 0.050000 | 397959018.289024 | 8 | 7 | 4 | 6.000000 | 0.088889 | 0.533333 | 0.152381 | 2019.875000 |
| wadi_epic2_pred_recon_tcn | cross | 0.050000 | 0.000000 | 0 | 15 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | NaN |
| wadi_epic2_pred_recon_gru | total | 0.050000 | 2782100871.951169 | 11 | 4 | 15 | 125.000000 | 0.019366 | 0.733333 | 0.037736 | 2917.272727 |
| wadi_epic2_pred_recon_gru | pred | 0.050000 | 3301613403.096618 | 11 | 4 | 20 | 125.000000 | 0.016641 | 0.733333 | 0.032544 | 2792.727273 |
| wadi_epic2_pred_recon_gru | recon | 0.050000 | 2262402795.549980 | 8 | 7 | 7 | 101.000000 | 0.016360 | 0.533333 | 0.031746 | 739.000000 |
| wadi_epic2_pred_recon_gru | cross | 0.050000 | 0.000000 | 0 | 15 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | NaN |
| wadi_epic2_full_manual_subsystem | total | 0.050000 | 139943489.116910 | 10 | 5 | 20 | 81.000000 | 0.017986 | 0.666667 | 0.035026 | 3100.800000 |
| wadi_epic2_full_manual_subsystem | pred | 0.050000 | 87716874.832236 | 12 | 3 | 17 | 70.000000 | 0.078947 | 0.800000 | 0.143713 | 2934.416667 |
| wadi_epic2_full_manual_subsystem | recon | 0.050000 | 333448452.856153 | 7 | 8 | 7 | 119.000000 | 0.016018 | 0.466667 | 0.030973 | 713.857143 |
| wadi_epic2_full_manual_subsystem | cross | 0.050000 | 34201.260876 | 7 | 8 | 4 | 123.000000 | 0.259259 | 0.466667 | 0.333333 | 5539.428571 |
| wadi_epic2_full_corr_robust | total | 0.050000 | 91450242.955774 | 11 | 4 | 13 | 40.000000 | 0.083333 | 0.733333 | 0.149660 | 3508.636364 |
| wadi_epic2_full_corr_robust | pred | 0.050000 | 121276331.093054 | 12 | 3 | 17 | 70.000000 | 0.080537 | 0.800000 | 0.146341 | 2934.416667 |
| wadi_epic2_full_corr_robust | recon | 0.050000 | 153097396.525584 | 7 | 8 | 3 | 58.000000 | 0.368421 | 0.466667 | 0.411765 | 4563.857143 |
| wadi_epic2_full_corr_robust | cross | 0.050000 | 184833.150562 | 7 | 8 | 4 | 123.000000 | 0.259259 | 0.466667 | 0.333333 | 5539.428571 |
| wadi_epic2_full_hierarchical | total | 0.050000 | 86706895.861728 | 12 | 3 | 17 | 77.000000 | 0.072727 | 0.800000 | 0.133333 | 3117.333333 |
| wadi_epic2_full_hierarchical | pred | 0.050000 | 107305288.984920 | 12 | 3 | 17 | 70.000000 | 0.080000 | 0.800000 | 0.145455 | 2934.416667 |
| wadi_epic2_full_hierarchical | recon | 0.050000 | 152959176.825072 | 8 | 7 | 4 | 66.000000 | 0.242424 | 0.533333 | 0.333333 | 1884.625000 |
| wadi_epic2_full_hierarchical | cross | 0.050000 | 34429.017085 | 7 | 8 | 4 | 123.000000 | 0.259259 | 0.466667 | 0.333333 | 5539.571429 |

## Experimento 5 — Utilidade do Cross por Domínio
A comparação abaixo mede o delta de adicionar `cross` ao detector `pred+recon`, com a melhor estratégia de grouping usada em cada domínio. A interpretação correta é domínio-específica; não há evidência de ganho universal.

Fonte: `reports/tables/paper_cross_utility_by_domain.csv`.

| dataset | grouping_for_full | pred_recon_run | full_run | pred_recon_far | full_far | delta_far | pred_recon_recall_at_far_0.05 | full_recall_at_far_0.05 | delta_recall_at_far_0.05 | pred_recon_restricted_pr_auc | full_restricted_pr_auc | delta_restricted_pr_auc | pred_recon_event_f1 | full_event_f1 | delta_event_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMAP | correlation | paper_cross_smap_pred_recon_tcn_seed42 | smap_full | 0.000024 | 0.000000 | -0.000024 | 0.032562 | 0.032836 | 0.000274 | 0.002808 | 0.002900 | 0.000093 | 0.318182 | 0.000000 | -0.318182 |
| MSL | correlation | paper_cross_msl_pred_recon_tcn_seed42 | msl_full | 0.002491 | 0.002521 | 0.000030 | 0.101468 | 0.102369 | 0.000901 | 0.034136 | 0.034282 | 0.000146 | 0.188679 | 0.185185 | -0.003494 |
| SWaT | manual | paper_cross_swat_pred_recon_tcn_seed42 | swat_full | 0.007329 | 0.012018 | 0.004690 | 0.646436 | 0.652368 | 0.005932 | 0.340461 | 0.319321 | -0.021140 | 0.002976 | 0.003072 | 0.000096 |
| WADI | manual_subsystem | wadi_epic2_pred_recon_tcn | wadi_epic2_full_manual_subsystem | 0.397013 | 0.396412 | -0.000601 | 0.008968 | 0.183789 | 0.174822 | 0.005783 | 0.179610 | 0.173827 | 0.266667 | 0.300578 | 0.033911 |

## Experimento 6 — Comparação com FAR Casado
Neste bloco, a comparação entre modelos é feita no mesmo orçamento de FAR. Primeiro vem o resumo agregado; depois, o dump completo por run/seed.

Fonte: `reports/tables/paper_matched_far_summary.csv` e `reports/tables/paper_matched_far_raw.csv`.

### Resumo agregado em FAR casado
| dataset | model_alias | model_display | target_far | count | empirical_far_mean | empirical_far_std | recall_mean | recall_std | event_f1_mean | event_f1_std | mean_time_to_detection_mean | mean_time_to_detection_std | precision_mean | precision_std | f1_mean | f1_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMAP | gru_forecaster | GRU Forecaster | 0.010000 | 3 | 0.005119 | 0.000092 | 0.004400 | 0.000630 | 0.030227 | 0.000631 | 133.446023 | 4.216252 | 0.111990 | 0.016031 | 0.008467 | 0.001212 |
| SMAP | gru_forecaster | GRU Forecaster | 0.050000 | 3 | 0.047207 | 0.000036 | 0.031733 | 0.000243 | 0.008445 | 0.000025 | 148.245902 | 0.092735 | 0.089773 | 0.000687 | 0.046891 | 0.000359 |
| SMAP | temporal_autoencoder | Temporal Autoencoder | 0.010000 | 3 | 0.006463 | 0.000073 | 0.034512 | 0.000496 | 0.239779 | 0.014867 | 178.666667 | 1.594637 | 0.439299 | 0.006309 | 0.063996 | 0.000919 |
| SMAP | temporal_autoencoder | Temporal Autoencoder | 0.050000 | 3 | 0.049085 | 0.000420 | 0.058200 | 0.002865 | 0.151693 | 0.010431 | 179.888889 | 2.397272 | 0.148186 | 0.007295 | 0.083576 | 0.004115 |
| SMAP | cmad_full | CMAD-LFA | 0.010000 | 3 | 0.005166 | 0.000086 | 0.004083 | 0.000589 | 0.030968 | 0.002603 | 129.435629 | 7.364284 | 0.103924 | 0.014979 | 0.007858 | 0.001133 |
| SMAP | cmad_full | CMAD-LFA | 0.050000 | 3 | 0.047056 | 0.000036 | 0.032763 | 0.000244 | 0.008674 | 0.000122 | 149.712057 | 2.108498 | 0.092686 | 0.000691 | 0.048413 | 0.000361 |
| MSL | gru_forecaster | GRU Forecaster | 0.010000 | 3 | 0.007129 | 0.001565 | 0.050734 | 0.009198 | 0.076307 | 0.001867 | 37.603724 | 3.351976 | 0.458108 | 0.008758 | 0.091023 | 0.014508 |
| MSL | gru_forecaster | GRU Forecaster | 0.050000 | 3 | 0.049437 | 0.000353 | 0.104859 | 0.002989 | 0.021550 | 0.000064 | 15.976530 | 2.270446 | 0.200131 | 0.005705 | 0.137614 | 0.003923 |
| MSL | temporal_autoencoder | Temporal Autoencoder | 0.010000 | 3 | 0.008886 | 0.000054 | 0.067602 | 0.000458 | 0.198693 | 0.001849 | 29.200000 | 0.588784 | 0.472973 | 0.003206 | 0.118297 | 0.000802 |
| MSL | temporal_autoencoder | Temporal Autoencoder | 0.050000 | 3 | 0.049275 | 0.000000 | 0.106232 | 0.000000 | 0.233765 | 0.009133 | 7.000000 | 0.074227 | 0.202753 | 0.000000 | 0.139417 | 0.000000 |
| MSL | cmad_full | CMAD-LFA | 0.010000 | 3 | 0.005539 | 0.000234 | 0.048330 | 0.001987 | 0.116245 | 0.004475 | 42.123417 | 3.725675 | 0.507207 | 0.020857 | 0.088251 | 0.003629 |
| MSL | cmad_full | CMAD-LFA | 0.050000 | 3 | 0.049665 | 0.000234 | 0.102927 | 0.001985 | 0.021429 | 0.000265 | 12.570707 | 1.562537 | 0.196445 | 0.003788 | 0.135080 | 0.002605 |
| SWaT | gru_forecaster | GRU Forecaster | 0.010000 | 3 | 0.008785 | 0.000182 | 0.030721 | 0.002972 | 0.002049 | 0.000333 | 0.000000 | 0.000000 | 0.176372 | 0.017063 | 0.052327 | 0.005062 |
| SWaT | gru_forecaster | GRU Forecaster | 0.050000 | 3 | 0.045839 | 0.000504 | 0.644844 | 0.008232 | 0.001199 | 0.000289 | 0.000000 | 0.000000 | 0.462784 | 0.005908 | 0.538851 | 0.006879 |
| SWaT | temporal_autoencoder | Temporal Autoencoder | 0.010000 | 3 | 0.008244 | 0.000152 | 0.039551 | 0.002475 | 0.005991 | 0.000923 | 0.000000 | 0.000000 | 0.227069 | 0.014210 | 0.067368 | 0.004216 |
| SWaT | temporal_autoencoder | Temporal Autoencoder | 0.050000 | 3 | 0.045865 | 0.000764 | 0.644416 | 0.012480 | 0.003521 | 0.000944 | 0.000000 | 0.000000 | 0.462477 | 0.008957 | 0.538494 | 0.010429 |
| SWaT | cmad_full | CMAD-LFA | 0.010000 | 3 | 0.009763 | 0.000024 | 0.014744 | 0.000384 | 0.002536 | 0.000575 | 0.000000 | 0.000000 | 0.084647 | 0.002207 | 0.025114 | 0.000655 |
| SWaT | cmad_full | CMAD-LFA | 0.050000 | 3 | 0.046169 | 0.000571 | 0.639443 | 0.009329 | 0.001714 | 0.000511 | 0.000000 | 0.000000 | 0.458908 | 0.006695 | 0.534338 | 0.007795 |
| WADI | gru_forecaster | GRU Forecaster | 0.010000 | 3 | 0.004844 | 0.003480 | 0.024592 | 0.027833 | 0.075983 | 0.078584 | 4184.642857 | 1346.642857 | 0.651625 | 0.460928 | 0.046565 | 0.052145 |
| WADI | gru_forecaster | GRU Forecaster | 0.050000 | 3 | 0.045739 | 0.004168 | 0.086082 | 0.060924 | 0.082364 | 0.068678 | 3715.216450 | 1284.155151 | 0.907056 | 0.096512 | 0.152240 | 0.104583 |
| WADI | temporal_autoencoder | Temporal Autoencoder | 0.010000 | 3 | 0.000000 | 0.000000 | 0.001778 | 0.002515 | 0.095238 | 0.134687 | 4325.500000 | 0.000000 | 0.333333 | 0.471405 | 0.003538 | 0.005003 |
| WADI | temporal_autoencoder | Temporal Autoencoder | 0.050000 | 3 | 0.025626 | 0.019899 | 0.055320 | 0.072011 | 0.112110 | 0.103677 | 2680.291667 | 1599.958333 | 0.606130 | 0.432635 | 0.096137 | 0.123672 |
| WADI | cmad_full | CMAD-LFA | 0.010000 | 3 | 0.002706 | 0.001703 | 0.010504 | 0.000104 | 0.262260 | 0.016332 | 5187.042328 | 486.833666 | 0.984447 | 0.009787 | 0.020787 | 0.000207 |
| WADI | cmad_full | CMAD-LFA | 0.050000 | 3 | 0.042230 | 0.005402 | 0.024080 | 0.004025 | 0.187091 | 0.067200 | 3290.944444 | 297.020960 | 0.902306 | 0.003666 | 0.046876 | 0.007642 |

### Resultados completos em FAR casado
```csv
dataset,seed,run,model_alias,model_display,threshold,target_far,empirical_far,precision,recall,f1,event_precision,event_recall,event_f1,mean_time_to_detection
SMAP,42,paper_main_smap_gru_forecaster_seed42,gru_forecaster,GRU Forecaster,0.1539571285247804,0.01,0.0050483780543089,0.1242438343415542,0.0048815269855199,0.0093939660480253,0.0153920153920153,0.4776119402985074,0.0298229263746505,139.1875
SMAP,42,paper_main_smap_gru_forecaster_seed42,gru_forecaster,GRU Forecaster,0.0298156744365268,0.05,0.0471977746363263,0.0899451743043343,0.031793915459997,0.0469809536674321,0.0042337590227651,0.9104477611940298,0.0084283246977547,148.18032786885246
SMAP,1337,paper_main_smap_gru_forecaster_seed1337,gru_forecaster,GRU Forecaster,0.1566898729184165,0.01,0.0052495620894169,0.0893438808748255,0.0035103115401491,0.006755211540153,0.0160662122687439,0.4925373134328358,0.0311173974540311,129.1818181818182
SMAP,1337,paper_main_smap_gru_forecaster_seed1337,gru_forecaster,GRU Forecaster,0.0296641086232872,0.05,0.0471682676445104,0.0905141202027516,0.0319950270586514,0.0472781304876401,0.0042597765363128,0.9104477611940298,0.0084798776673385,148.18032786885246
SMAP,2025,paper_main_smap_gru_forecaster_seed2025,gru_forecaster,GRU Forecaster,0.1583043771173489,0.01,0.0050591078695147,0.1223825034899953,0.0048083954951001,0.0092532324742721,0.0153477218225419,0.4776119402985074,0.0297397769516728,131.96875
SMAP,2025,paper_main_smap_gru_forecaster_seed2025,gru_forecaster,GRU Forecaster,0.030071231457007,0.05,0.0472541061661565,0.0888590048619013,0.0314099751352932,0.0464136161015804,0.0042328776628963,0.9104477611940298,0.0084265782566652,148.37704918032787
SMAP,42,paper_main_smap_temporal_autoencoder_seed42,temporal_autoencoder,Temporal Autoencoder,0.0008292236124357,0.01,0.0065129978298948,0.4349546195019781,0.0341706888986397,0.0633634499008356,0.2,0.2537313432835821,0.2236842105263158,179.76470588235293
SMAP,42,paper_main_smap_temporal_autoencoder_seed42,temporal_autoencoder,Temporal Autoencoder,0.0004065606600356,0.05,0.049644172503239,0.1384880364956708,0.0543915459997074,0.0781065399459161,0.0848056537102473,0.3582089552238806,0.1371428571428571,179.5
SMAP,1337,paper_main_smap_temporal_autoencoder_seed1337,temporal_autoencoder,Temporal Autoencoder,0.0008465443760034,0.01,0.0065156802836963,0.4347218989993018,0.0341524060260348,0.0633295475734409,0.2207792207792207,0.2537313432835821,0.2361111111111111,179.8235294117647
SMAP,1337,paper_main_smap_temporal_autoencoder_seed1337,temporal_autoencoder,Temporal Autoencoder,0.0004090292576113,0.05,0.0489816064142835,0.1499860348198491,0.0589074155331285,0.0845913518338628,0.1038961038961039,0.3582089552238806,0.1610738255033557,183.0
SMAP,2025,paper_main_smap_temporal_autoencoder_seed2025,temporal_autoencoder,Temporal Autoencoder,0.0007800786939084,0.01,0.0063600979632128,0.4482196881545264,0.0352128126371215,0.0652958825623379,0.265625,0.2537313432835821,0.2595419847328244,176.41176470588235
SMAP,2025,paper_main_smap_temporal_autoencoder_seed2025,temporal_autoencoder,Temporal Autoencoder,0.0003634562391797,0.05,0.0486302049662949,0.1560841634857089,0.0613024718443761,0.0880306650213972,0.100418410041841,0.3582089552238806,0.1568627450980392,177.16666666666666
SMAP,42,smap_full,cmad_full,CMAD-LFA,527.9973038017873,0.01,0.0050698376847204,0.1205211726384364,0.0047352640046804,0.0091124989005189,0.014954172696575,0.4626865671641791,0.0289719626168224,135.5806451612903
SMAP,42,smap_full,cmad_full,CMAD-LFA,99.6743412808562,0.05,0.0470448747696442,0.0928933485052239,0.0328360391984788,0.0485208699176009,0.0044314201986991,0.9253731343283582,0.0088206003698961,152.69354838709677
SMAP,1337,paper_main_smap_cmad_full_seed1337,cmad_full,CMAD-LFA,522.2630379050855,0.01,0.0051476288449622,0.1070265239646347,0.004205060699137,0.0080921804908083,0.0151219512195121,0.4626865671641791,0.0292867264997638,133.6451612903226
SMAP,1337,paper_main_smap_cmad_full_seed1337,cmad_full,CMAD-LFA,98.01411188259802,0.05,0.0470180502316298,0.0934105720492396,0.0330188679245283,0.0487910306632446,0.0042810021755912,0.9104477611940298,0.0085219335009779,148.18032786885246
SMAP,2025,paper_main_smap_cmad_full_seed2025,cmad_full,CMAD-LFA,544.4041742730055,0.01,0.0052790690812327,0.0842252210330386,0.0033091999414948,0.0063681942123317,0.0178830352827452,0.5522388059701493,0.0346441947565543,119.08108108108108
SMAP,2025,paper_main_smap_cmad_full_seed2025,cmad_full,CMAD-LFA,105.83501685609176,0.05,0.0471038887532759,0.0917554567083893,0.0324338160011701,0.0479265162771849,0.0043602573266619,0.9104477611940298,0.0086789499893291,148.2622950819672
MSL,42,paper_main_msl_gru_forecaster_seed42,gru_forecaster,GRU Forecaster,0.0200865191861463,0.01,0.0093415356573251,0.4459459459459459,0.0637393767705382,0.1115367282559711,0.0395136778115501,0.7222222222222222,0.0749279538904899,34.42307692307692
MSL,42,paper_main_msl_gru_forecaster_seed42,gru_forecaster,GRU Forecaster,0.0182260900043213,0.05,0.0489557226399331,0.2079134922585402,0.1089363893896471,0.1429657794676806,0.010948905109489,0.9166666666666666,0.021639344262295,14.606060606060606
MSL,1337,paper_main_msl_gru_forecaster_seed1337,gru_forecaster,GRU Forecaster,0.0217732284873274,0.01,0.0059998481051112,0.4662162162162162,0.0444244141127993,0.0811192099694333,0.0423387096774193,0.5833333333333334,0.0789473684210526,42.23809523809524
MSL,1337,paper_main_msl_gru_forecaster_seed1337,gru_forecaster,GRU Forecaster,0.0181430681098495,0.05,0.0497911445279866,0.1943966576554436,0.1018542364151429,0.1336713138994507,0.0108695652173913,0.9444444444444444,0.0214917825537294,19.176470588235293
MSL,2025,paper_main_msl_gru_forecaster_seed2025,gru_forecaster,GRU Forecaster,0.0217416958986365,0.01,0.0060454165717323,0.4621621621621621,0.0440381148596446,0.0804138255349165,0.0402414486921529,0.5555555555555556,0.0750469043151969,36.15
MSL,2025,paper_main_msl_gru_forecaster_seed2025,gru_forecaster,GRU Forecaster,0.0181274081875181,0.05,0.0495633021948811,0.1980830670926517,0.1037857326809168,0.1362061681453316,0.0108834827144686,0.9444444444444444,0.0215189873417721,14.147058823529411
MSL,42,paper_main_msl_temporal_autoencoder_seed42,temporal_autoencoder,Temporal Autoencoder,0.0018358020218388,0.01,0.0088554720133667,0.4747747747747747,0.0678599021375225,0.1187471834159531,0.3571428571428571,0.1388888888888889,0.2,28.4
MSL,42,paper_main_msl_temporal_autoencoder_seed42,temporal_autoencoder,Temporal Autoencoder,0.0007026807525564,0.05,0.0492747019062808,0.2027525190464487,0.1062322946175637,0.1394169835234474,0.2,0.3055555555555556,0.2417582417582418,6.909090909090909
MSL,1337,paper_main_msl_temporal_autoencoder_seed1337,temporal_autoencoder,Temporal Autoencoder,0.0018298108851415,0.01,0.0089617984354826,0.4684684684684684,0.0669585372134947,0.117169896349707,0.3333333333333333,0.1388888888888889,0.196078431372549,29.8
MSL,1337,paper_main_msl_temporal_autoencoder_seed1337,temporal_autoencoder,Temporal Autoencoder,0.0006697741983547,0.05,0.0492747019062808,0.2027525190464487,0.1062322946175637,0.1394169835234474,0.173076923076923,0.3055555555555556,0.2209821428571428,7.090909090909091
MSL,2025,paper_main_msl_temporal_autoencoder_seed2025,temporal_autoencoder,Temporal Autoencoder,0.0017327845029897,0.01,0.008840282524493,0.4756756756756757,0.0679886685552408,0.1189725101397025,0.3571428571428571,0.1388888888888889,0.2,29.4
MSL,2025,paper_main_msl_temporal_autoencoder_seed2025,temporal_autoencoder,Temporal Autoencoder,0.000656193778932,0.05,0.0492747019062808,0.2027525190464487,0.1062322946175637,0.1394169835234474,0.1956521739130435,0.3055555555555556,0.2385542168674699,7.0
MSL,42,msl_full,cmad_full,CMAD-LFA,1154.4781793542916,0.01,0.0054378370167843,0.5162162162162162,0.0491887715683749,0.089818951328474,0.064516129032258,0.5555555555555556,0.1156069364161849,39.4
MSL,42,msl_full,cmad_full,CMAD-LFA,884.2489067479304,0.05,0.0497303865724918,0.1953797001720324,0.1023693020860159,0.1343472750316856,0.0107095046854083,0.8888888888888888,0.0211640211640211,10.46875
MSL,1337,paper_main_msl_cmad_full_seed1337,cmad_full,CMAD-LFA,858.2347578036781,0.01,0.0058631427052479,0.4783783783783784,0.0455833118722637,0.0832353632729837,0.0674486803519061,0.6388888888888888,0.1220159151193634,47.391304347826086
MSL,1337,paper_main_msl_cmad_full_seed1337,cmad_full,CMAD-LFA,677.8698845785841,0.05,0.0499126604389762,0.1924305726222659,0.1008241050733968,0.132319391634981,0.0107913669064748,0.9166666666666666,0.0213316095669036,14.212121212121213
MSL,2025,paper_main_msl_cmad_full_seed2025,cmad_full,CMAD-LFA,509.1650290773284,0.01,0.0053163211057947,0.527027027027027,0.050218902910121,0.0916999764871855,0.0620915032679738,0.5277777777777778,0.1111111111111111,39.578947368421055
MSL,2025,paper_main_msl_cmad_full_seed2025,cmad_full,CMAD-LFA,390.733278882374,0.05,0.0493506493506493,0.2015237159007127,0.1055884625289724,0.1385720321081537,0.0110306790761806,0.8888888888888888,0.0217909431392577,13.03125
SWaT,42,paper_main_swat_gru_forecaster_seed42,gru_forecaster,GRU Forecaster,1209.9139434968,0.01,0.0087031196922797,0.1840445659028799,0.032057267351385,0.0546035705932798,0.0008810572687224,1.0,0.0017605633802816,0.0
SWaT,42,paper_main_swat_gru_forecaster_seed42,gru_forecaster,GRU Forecaster,209.8301201441779,0.05,0.0456019704499769,0.4655559789249628,0.6487065414401054,0.5420790943165302,0.0004397537379067,1.0,0.0008791208791208,0.0
SWaT,1337,paper_main_swat_gru_forecaster_seed1337,gru_forecaster,GRU Forecaster,2175.0600279228183,0.01,0.0090372082750827,0.1527223039730922,0.0266014902693103,0.0453106727995634,0.0012594458438287,1.0,0.0025157232704402,0.0
SWaT,1337,paper_main_swat_gru_forecaster_seed1337,gru_forecaster,GRU Forecaster,108.91870987475215,0.05,0.0453743866167252,0.4682232061911206,0.652423060727559,0.5451847318901553,0.0005694760820045,1.0,0.0011383039271485,0.0
SWaT,2025,paper_main_swat_gru_forecaster_seed2025,gru_forecaster,GRU Forecaster,3114.8766427351943,0.01,0.0086145525847581,0.1923481185621189,0.0335035975174383,0.0570671240352381,0.0009363295880149,1.0,0.0018709073900841,0.0
SWaT,2025,paper_main_swat_gru_forecaster_seed2025,gru_forecaster,GRU Forecaster,174.43660203176526,0.05,0.0465392122460282,0.4545717326465989,0.6334010728474396,0.5292893750478085,0.0007898894154818,1.0,0.0015785319652722,0.0
SWaT,42,paper_main_swat_temporal_autoencoder_seed42,temporal_autoencoder,Temporal Autoencoder,2526.266976974722,0.01,0.0081122986079268,0.2394366197183098,0.0417055711173358,0.071037654946597,0.0024038461538461,1.0,0.0047961630695443,0.0
SWaT,42,paper_main_swat_temporal_autoencoder_seed42,temporal_autoencoder,Temporal Autoencoder,952.5878798901732,0.05,0.0464596139595214,0.4555046052372256,0.6347009391992091,0.5303755832632142,0.0014513788098693,1.0,0.0028985507246376,0.0
SWaT,1337,paper_main_swat_temporal_autoencoder_seed1337,temporal_autoencoder,Temporal Autoencoder,2486.371107245236,0.01,0.0081638693287622,0.2346016396888795,0.0408634041852034,0.06960318079052,0.0035335689045936,1.0,0.0070422535211267,0.0
SWaT,1337,paper_main_swat_temporal_autoencoder_seed1337,temporal_autoencoder,Temporal Autoencoder,454.4540428276637,0.05,0.0447858077376261,0.4751212077415286,0.6620347485399388,0.5532165532012545,0.0024330900243309,1.0,0.0048543689320388,0.0
SWaT,2025,paper_main_swat_temporal_autoencoder_seed2025,temporal_autoencoder,Temporal Autoencoder,1918.207655096774,0.01,0.0084564771143715,0.2071683834349379,0.0360850222441917,0.061464099165822,0.003076923076923,1.0,0.0061349693251533,0.0
SWaT,2025,paper_main_swat_temporal_autoencoder_seed2025,temporal_autoencoder,Temporal Autoencoder,671.1092075367064,0.05,0.0463486247994627,0.4568053712438739,0.6365134289009722,0.5318901552818787,0.0014064697609001,1.0,0.0028089887640449,0.0
SWaT,42,swat_full,cmad_full,CMAD-LFA,10057.150687787198,0.01,0.0097423818273748,0.0866092074837082,0.01508577287124,0.0256957979262493,0.0008944543828264,1.0,0.001787310098302,0.0
SWaT,42,swat_full,cmad_full,CMAD-LFA,2384.251215826419,0.05,0.0453777499246058,0.468183789039404,0.6523681367972025,0.5451388357683776,0.0012180267965895,1.0,0.0024330900243309,0.0
SWaT,1337,paper_main_swat_cmad_full_seed1337,cmad_full,CMAD-LFA,14159.842794442307,0.01,0.0097961947534639,0.0815640109312592,0.0142069899855366,0.0241989553286037,0.0015948963317384,1.0,0.0031847133757961,0.0
SWaT,1337,paper_main_swat_cmad_full_seed1337,cmad_full,CMAD-LFA,4299.678641291526,0.05,0.0467051354348028,0.4526271531619125,0.6306914922831878,0.5270251663734414,0.0007082152974504,1.0,0.0014154281670205,0.0
SWaT,2025,paper_main_swat_cmad_full_seed2025,cmad_full,CMAD-LFA,11056.85383323263,0.01,0.0097513506483897,0.0857683413916333,0.0149393090569561,0.025446324159975,0.0013192612137203,1.0,0.0026350461133069,0.0
SWaT,2025,paper_main_swat_cmad_full_seed2025,cmad_full,CMAD-LFA,3186.9117725664,0.05,0.0464248597780889,0.4559119158049639,0.6352684864795591,0.5308498431882506,0.0006476683937823,1.0,0.001294498381877,0.0
WADI,42,paper_main_wadi_gru_forecaster_seed42,gru_forecaster,GRU Forecaster,27182434.0,0.01,0.0080184424175603,0.9923165578179024,0.0635045514053731,0.1193698767828362,0.0225409836065573,0.7333333333333333,0.0437375745526839,2838.0
WADI,42,paper_main_wadi_gru_forecaster_seed42,gru_forecaster,GRU Forecaster,27146726.0,0.05,0.0493134208679963,0.98109873223204,0.1569666312224564,0.2706343024580478,0.0170278637770897,0.7333333333333333,0.0332829046898638,2808.181818181818
WADI,1337,paper_main_wadi_gru_forecaster_seed1337,gru_forecaster,GRU Forecaster,7751287808.0,0.01,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
WADI,1337,paper_main_wadi_gru_forecaster_seed1337,gru_forecaster,GRU Forecaster,6874628065.125628,0.05,0.0398917510273629,0.7707373271889401,0.0082238762853648,0.016274105562752,0.1111111111111111,0.4666666666666667,0.1794871794871795,5531.285714285715
WADI,2025,paper_main_wadi_gru_forecaster_seed2025,gru_forecaster,GRU Forecaster,71107226.65326814,0.01,0.0065149844642678,0.962557603686636,0.0102706257644578,0.0203243874404772,0.1147540983606557,0.4666666666666667,0.1842105263157894,5531.285714285715
WADI,2025,paper_main_wadi_gru_forecaster_seed2025,gru_forecaster,GRU Forecaster,27226336.673366837,0.05,0.0480104239751428,0.9693322235738524,0.0930564177581639,0.1698108975077951,0.0175718849840255,0.7333333333333333,0.0343213728549142,2806.181818181818
WADI,42,paper_main_wadi_temporal_autoencoder_seed42,temporal_autoencoder,Temporal Autoencoder,98003280.0,0.01,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
WADI,42,paper_main_wadi_temporal_autoencoder_seed42,temporal_autoencoder,Temporal Autoencoder,27109991.577889446,0.05,0.0485115766262403,0.9814074984634296,0.1570280951707776,0.2707374065458938,0.0483870967741935,0.4,0.0863309352517985,1080.3333333333333
WADI,1337,paper_main_wadi_temporal_autoencoder_seed1337,temporal_autoencoder,Temporal Autoencoder,7192739328.0,0.01,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
WADI,1337,paper_main_wadi_temporal_autoencoder_seed1337,temporal_autoencoder,Temporal Autoencoder,7192739328.0,0.05,0.0,0.0,0.0,0.0,0.0,0.0,0.0,
WADI,2025,paper_main_wadi_temporal_autoencoder_seed2025,temporal_autoencoder,Temporal Autoencoder,2943301755.4974613,0.01,0.0,1.0,0.0053350707142725,0.0106135175618255,0.3076923076923077,0.2666666666666666,0.2857142857142857,4325.5
WADI,2025,paper_main_wadi_temporal_autoencoder_seed2025,temporal_autoencoder,Temporal Autoencoder,785991128.1207538,0.05,0.0283652400521198,0.8369815668202765,0.0089307116910576,0.017672851556561,0.2352941176470588,0.2666666666666666,0.25,4280.25
WADI,42,wadi_full,cmad_full,CMAD-LFA,87221252.6109547,0.01,0.0051117570411947,0.970622119815668,0.0103566752921074,0.0204946695614627,0.1836734693877551,0.6,0.28125,4498.555555555556
WADI,42,wadi_full,cmad_full,CMAD-LFA,86189475.12414552,0.05,0.042096822692192,0.903203503111316,0.0240877213470438,0.0469240163797025,0.0745341614906832,0.8,0.1363636363636363,3117.333333333333
WADI,1337,paper_main_wadi_cmad_full_seed1337,cmad_full,CMAD-LFA,58967456.16892263,0.01,0.001603688483512,0.9907834101382488,0.0105717991112313,0.0209203748639263,0.1627906976744186,0.4666666666666667,0.2413793103448276,5531.285714285715
WADI,1337,paper_main_wadi_cmad_full_seed1337,cmad_full,CMAD-LFA,57911796.85055599,0.05,0.0356820687581437,0.8974358974358975,0.0191460199020264,0.0374921765923643,0.1746031746031746,0.7333333333333333,0.282051282051282,3709.0
WADI,2025,paper_main_wadi_cmad_full_seed2025,cmad_full,CMAD-LFA,127638588.85500534,0.01,0.001403227423073,0.9919354838709676,0.0105840919008955,0.0209447008812099,0.1842105263157894,0.4666666666666667,0.2641509433962263,5531.285714285715
WADI,2025,paper_main_wadi_cmad_full_seed2025,cmad_full,CMAD-LFA,119686235.7787324,0.05,0.0489124987471183,0.9062800076819666,0.0290048372127328,0.0562106918238993,0.0784313725490196,0.8,0.1428571428571428,3046.5
```

## Experimento 7 — Robustez a Falha Parcial de Sensores
Este estudo aplicou `channel dropout` apenas no contexto de teste, nas taxas `0%`, `5%`, `10%` e `20%`, preservando ao menos um canal por amostra.

Fonte: `reports/tables/paper_sensor_dropout_robustness.csv`.

| dataset | run | dropout_rate | far | recall_at_far_0.05 | event_f1 | mean_time_to_detection | delta_recall_at_far_0.05 | delta_event_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMAP | paper_dropout_smap_r00 | 0.000000 | 0.000067 | 0.033019 | 0.309278 | 381.800000 | 0.000000 | 0.000000 |
| SMAP | paper_dropout_smap_r05 | 0.050000 | 0.000072 | 0.034975 | 0.320755 | 325.941176 | 0.001956 | 0.011476 |
| SMAP | paper_dropout_smap_r10 | 0.100000 | 0.000153 | 0.035542 | 0.278689 | 317.294118 | 0.002523 | -0.030590 |
| SMAP | paper_dropout_smap_r20 | 0.200000 | 0.000354 | 0.032891 | 0.235294 | 270.000000 | -0.000128 | -0.073984 |
| MSL | paper_dropout_msl_r00 | 0.000000 | 0.002658 | 0.100824 | 0.242424 | 56.000000 | 0.000000 | 0.000000 |
| MSL | paper_dropout_msl_r05 | 0.050000 | 0.003053 | 0.102369 | 0.275000 | 41.000000 | 0.001545 | 0.032576 |
| MSL | paper_dropout_msl_r10 | 0.100000 | 0.003281 | 0.102498 | 0.239130 | 41.000000 | 0.001674 | -0.003294 |
| MSL | paper_dropout_msl_r20 | 0.200000 | 0.003995 | 0.106232 | 0.214286 | 115.133333 | 0.005408 | -0.028139 |
| SWaT | paper_dropout_swat_r00 | 0.000000 | 0.014329 | 0.630691 | 0.003328 | 1027 | 0.000000 | 0.000000 |
| SWaT | paper_dropout_swat_r05 | 0.050000 | 0.013239 | 0.628037 | 0.001011 | 1027 | -0.002655 | -0.002317 |
| SWaT | paper_dropout_swat_r10 | 0.100000 | 0.012546 | 0.619121 | 0.000748 | 1027 | -0.011571 | -0.002580 |
| SWaT | paper_dropout_swat_r20 | 0.200000 | 0.011690 | 0.608301 | 0.000671 | 1027 | -0.022391 | -0.002656 |
| WADI | paper_dropout_wadi_r00 | 0.000000 | 0.396312 | 0.019146 | 0.412371 | 2437.833333 | 0.000000 | 0.000000 |
| WADI | paper_dropout_wadi_r05 | 0.050000 | 0.396312 | 0.018912 | 0.330579 | 2437.833333 | -0.000234 | -0.081793 |
| WADI | paper_dropout_wadi_r10 | 0.100000 | 0.396312 | 0.018568 | 0.254777 | 2437.833333 | -0.000578 | -0.157594 |
| WADI | paper_dropout_wadi_r20 | 0.200000 | 0.396312 | 0.018341 | 0.242424 | 1723.250000 | -0.000805 | -0.169947 |

## Experimento 8 — Sweep Curto de Horizon e Window em WADI
O sweep abaixo foi exploratório e usou orçamento reduzido. Ele compara as famílias `pred_recon_gru` e `full_manual_subsystem` para `horizon in {1,3,5}` e `window_size in {64,128,256}`, mais as referências já existentes `wadi_epic2_pred_recon_gru` e `wadi_epic2_full_manual_subsystem`.

Fonte: `reports/tables/paper_wadi_horizon_window_sweep.csv`.

| run | family | horizon | window_size | far | recall_at_far_0.05 | restricted_pr_auc | event_f1 | mean_time_to_detection |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| paper_wadi_full_manual_subsystem_h1_w64 | full_manual_subsystem | 1 | 64 | 0.400421 | 0.024134 | 0.020437 | 0.364486 | 2169.923077 |
| wadi_epic2_full_manual_subsystem | full_manual_subsystem | 1 | 128 | 0.396412 | 0.183789 | 0.179610 | 0.300578 | 2014 |
| paper_wadi_full_manual_subsystem_h1_w256 | full_manual_subsystem | 1 | 256 | 0.420467 | 0.023713 | 0.020465 | 0.366972 | 2118.416667 |
| paper_wadi_full_manual_subsystem_h3_w64 | full_manual_subsystem | 3 | 64 | 0.400543 | 0.023847 | 0.019922 | 0.396040 | 2403.750000 |
| paper_wadi_full_manual_subsystem_h3_w128 | full_manual_subsystem | 3 | 128 | 0.456428 | 0.019026 | 0.015720 | 0.341880 | 2295.583333 |
| paper_wadi_full_manual_subsystem_h3_w256 | full_manual_subsystem | 3 | 256 | 0.396723 | 0.023789 | 0.020441 | 0.412371 | 2437.833333 |
| paper_wadi_full_manual_subsystem_h5_w64 | full_manual_subsystem | 5 | 64 | 0.400665 | 0.024046 | 0.020458 | 0.396040 | 2405.083333 |
| paper_wadi_full_manual_subsystem_h5_w128 | full_manual_subsystem | 5 | 128 | 0.396633 | 0.019226 | 0.015979 | 0.366972 | 2406.333333 |
| paper_wadi_full_manual_subsystem_h5_w256 | full_manual_subsystem | 5 | 256 | 0.396633 | 0.023816 | 0.020694 | 0.380952 | 2437.833333 |
| paper_wadi_pred_recon_gru_h1_w64 | pred_recon_gru | 1 | 64 | 0.469179 | 0.005296 | 0.002627 | 0.429752 | 2191.230769 |
| wadi_epic2_pred_recon_gru | pred_recon_gru | 1 | 128 | 0.445324 | 0.103653 | 0.098457 | 0.224000 | 761.500000 |
| paper_wadi_pred_recon_gru_h1_w256 | pred_recon_gru | 1 | 256 | 0.446427 | 0.019247 | 0.016419 | 0.414894 | 2205 |
| paper_wadi_pred_recon_gru_h3_w64 | pred_recon_gru | 3 | 64 | 0.465775 | 0.000000 | 0.000000 | 0.267123 | 809.846154 |
| paper_wadi_pred_recon_gru_h3_w128 | pred_recon_gru | 3 | 128 | 0.401950 | 0.167641 | 0.162494 | 0.277228 | 834.642857 |
| paper_wadi_pred_recon_gru_h3_w256 | pred_recon_gru | 3 | 256 | 0.465775 | 0.000000 | 0.000000 | 0.261682 | 1189.928571 |
| paper_wadi_pred_recon_gru_h5_w64 | pred_recon_gru | 5 | 64 | 0.470114 | 0.060978 | 0.053355 | 0.429752 | 2192.538462 |
| paper_wadi_pred_recon_gru_h5_w128 | pred_recon_gru | 5 | 128 | 0.469207 | 0.055656 | 0.051533 | 0.401028 | 2197.461538 |
| paper_wadi_pred_recon_gru_h5_w256 | pred_recon_gru | 5 | 256 | 0.465679 | 0.018466 | 0.012397 | 0.459016 | 2077.571429 |

## Artefatos de Referência
- `reports/figures/paper_ranking_inversion.png`: figura principal de inversão de ranking.
- `reports/paper_final_suite_report.md`: resumo narrativo curto da suíte final.
- `reports/wadi_epic2_report.md`: resumo narrativo curto do WADI EPIC2.
- `reports/tables/paper_final_suite_manifest.json`: manifesto da suíte final.
- `reports/tables/wadi_epic2_analysis_manifest.json`: manifesto do WADI EPIC2.

## Validação Final do Estado do Repositório
- `make lint` passou.
- `make test` passou.
- `make typecheck` passou.

## Observações Finais
1. O documento inclui tabelas sintéticas e dumps completos para preservar rastreabilidade numérica.
2. Os experimentos de calibração, matched-FAR e dropout são reavaliações derivadas; eles não introduzem novo treino.
3. O sweep `WADI horizon/window` é exploratório e não substitui a tabela principal seeded do paper.
