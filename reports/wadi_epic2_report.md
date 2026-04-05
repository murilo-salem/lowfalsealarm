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
