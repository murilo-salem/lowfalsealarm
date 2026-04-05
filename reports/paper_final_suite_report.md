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
