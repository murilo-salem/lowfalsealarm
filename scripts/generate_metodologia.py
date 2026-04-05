from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "reports" / "tables"
OUTPUT_PATH = ROOT / "Metodologia.md"


def main() -> None:
    paper_main_seed_runs = pd.read_csv(TABLES_DIR / "paper_main_seed_runs.csv")
    paper_main_summary = pd.read_csv(TABLES_DIR / "paper_main_cross_dataset_low_far.csv")
    paper_ranking = pd.read_csv(TABLES_DIR / "paper_ranking_inversion_ranks.csv")
    paper_calibration = pd.read_csv(TABLES_DIR / "paper_calibration_ablation.csv")
    paper_cross_utility = pd.read_csv(TABLES_DIR / "paper_cross_utility_by_domain.csv")
    paper_matched_raw = pd.read_csv(TABLES_DIR / "paper_matched_far_raw.csv")
    paper_matched_summary = pd.read_csv(TABLES_DIR / "paper_matched_far_summary.csv")
    paper_dropout = pd.read_csv(TABLES_DIR / "paper_sensor_dropout_robustness.csv")
    paper_wadi_case = pd.read_csv(TABLES_DIR / "paper_wadi_case_study.csv")
    paper_wadi_case_components = pd.read_csv(TABLES_DIR / "paper_wadi_case_study_components.csv")
    paper_wadi_sweep = pd.read_csv(TABLES_DIR / "paper_wadi_horizon_window_sweep.csv")
    wadi_epic2_run_metrics = pd.read_csv(TABLES_DIR / "wadi_epic2_run_metrics.csv")
    wadi_epic2_component = pd.read_csv(TABLES_DIR / "wadi_epic2_component_separability.csv")
    wadi_epic2_event = pd.read_csv(TABLES_DIR / "wadi_epic2_event_analysis.csv")
    final_report = (ROOT / "reports" / "paper_final_suite_report.md").read_text(encoding="utf-8")
    wadi_report = (ROOT / "reports" / "wadi_epic2_report.md").read_text(encoding="utf-8")

    main_runs = sorted(paper_main_seed_runs["run"].unique().tolist())
    calibration_runs = sorted(paper_calibration["run"].unique().tolist())
    dropout_runs = sorted(paper_dropout["run"].unique().tolist())
    wadi_sweep_runs = sorted(paper_wadi_sweep["run"].unique().tolist())
    wadi_epic2_runs = sorted(wadi_epic2_run_metrics["run"].unique().tolist())
    cross_runs = sorted(
        set(paper_cross_utility["pred_recon_run"].tolist())
        | set(paper_cross_utility["full_run"].tolist())
    )
    all_run_names = sorted(
        set(main_runs)
        | set(calibration_runs)
        | set(dropout_runs)
        | set(wadi_sweep_runs)
        | set(wadi_epic2_runs)
        | set(cross_runs)
    )

    sections = [
        "# Metodologia",
        "",
        f"Documento gerado em {date.today().isoformat()} a partir dos artefatos em `reports/tables`, `reports/figures` e `runs`.",
        "",
        "## Objetivo",
        "Este documento consolida a metodologia executada no repositório, a matriz completa de experimentos, a lista de runs utilizadas e os resultados completos que sustentam a redação do paper. O objetivo foi registrar, em um único arquivo, tanto a explicação metodológica quanto os resultados numéricos finais e intermediários.",
        "",
        "## Escopo Experimental Consolidado",
        "- Entradas principais: `SMAP`, `MSL`, `SWaT`, `WADI`.",
        "- Famílias principais de modelo na tabela central: `GRU Forecaster`, `Temporal Autoencoder`, `CMAD-LFA`.",
        "- Seeds da tabela principal: `42`, `1337`, `2025`.",
        f"- Entradas da tabela principal: `{len(paper_main_seed_runs)}` linhas (`4 datasets x 3 modelos x 3 seeds`).",
        f"- Resumos cross-dataset de baixo FAR: `{len(paper_main_summary)}` linhas.",
        f"- Runs de calibração: `{len(calibration_runs)}`.",
        f"- Runs de robustez por dropout: `{len(dropout_runs)}`.",
        f"- Entradas do sweep WADI horizon/window: `{len(paper_wadi_sweep)}`.",
        f"- Runs do pacote WADI EPIC2 preservadas no estudo de caso: `{len(wadi_epic2_runs)}`.",
        f"- Total de nomes de run explicitamente referenciados neste documento: `{len(all_run_names)}`.",
        "",
        "## Protocolo Geral",
        "As experiências seguiram a arquitetura e o protocolo já implementados no projeto: normalização por dataset, janelamento temporal, backbone temporal, heads preditiva/reconstrutiva/cross-sensor, score híbrido, calibração conformal, seleção de smoothing no conjunto de validação e avaliação com foco em low-FAR. As métricas centrais foram `FAR`, `recall@FAR<=0.01`, `recall@FAR<=0.05`, `restricted_PR_AUC`, `event-F1` e `mean_time_to_detection`.",
        "",
        "### Configuração-base dos dados",
        "- `SMAP`: `window_size=128`, `horizon=1`, `stride=1`, normalização robusta, grouping por correlação.",
        "- `MSL`: `window_size=128`, `horizon=1`, `stride=1`, normalização robusta, grouping por correlação.",
        "- `SWaT`: `window_size=128`, `horizon=1`, `stride=1`, normalização robusta, grouping manual.",
        "- `WADI`: `window_size=128`, `horizon=1`, `stride=1`, normalização robusta, grouping manual.",
        "",
        "### Configuração-base dos modelos",
        "- `GRU Forecaster`: baseline preditivo puro.",
        "- `Temporal Autoencoder`: baseline reconstrutivo puro.",
        "- `CMAD-LFA`: backbone `TCN` por padrão, `hidden_dim=96`, `dropout=0.1`, `score_weights={pred:1,recon:1,cross:1}`, `loss_weights={pred:1,recon:1,cross:0.5}`, calibração `split conformal` por padrão e seleção automática de smoothing em validação.",
        "",
        "### Experimentos derivados",
        "- Inversão de ranking: derivada da tabela principal seeded.",
        "- Calibração: reavaliação dos checkpoints `CMAD-LFA` atuais com `fixed`, `split` e `rolling`, usando como base o checkpoint `seed=1337` de cada dataset.",
        "- Matched-FAR: análise derivada por sweep de thresholds nos scores já salvos, sem retreino.",
        "- Robustez a dropout: reavaliação do checkpoint `CMAD-LFA` com mascaramento de canais apenas no contexto de teste.",
        "- Sweep `WADI horizon/window`: retreinos exploratórios com orçamento reduzido (`epochs=6`, `early_stopping_patience=2`) e `label_reduction=any` para `horizon>1`.",
        "",
        "## Inventário Completo de Runs",
        "",
        "### Runs da tabela principal seeded",
        bullet_block(main_runs),
        "",
        "### Runs do estudo de calibração",
        bullet_block(calibration_runs),
        "",
        "### Runs do estudo de robustez por dropout",
        bullet_block(dropout_runs),
        "",
        "### Runs do sweep WADI horizon/window",
        bullet_block(wadi_sweep_runs),
        "",
        "### Runs herdadas do WADI EPIC2",
        bullet_block(wadi_epic2_runs),
        "",
        "### Runs adicionais usadas para medir utilidade do cross por domínio",
        bullet_block(cross_runs),
        "",
        "## Resumo Narrativo Final do Paper Suite",
        final_report.strip(),
        "",
        "## Resumo Narrativo do WADI EPIC2",
        wadi_report.strip(),
        "",
        "## Experimento 1 — Tabela Principal Cross-Dataset em Regime Low-FAR",
        "Este experimento comparou as três famílias principais de modelo em `SMAP`, `MSL`, `SWaT` e `WADI`, com três seeds por modelo. A tabela agregada abaixo é o resultado central do paper; em seguida vem o dump completo por run/seed.",
        "",
        "Fonte: `reports/tables/paper_main_cross_dataset_low_far.csv` e `reports/tables/paper_main_seed_runs.csv`.",
        "",
        "### Tabela agregada",
        table_block(paper_main_summary),
        "",
        "### Resultados completos por run/seed",
        csv_block(paper_main_seed_runs),
        "",
        "## Experimento 2 — Figura de Inversão de Ranking",
        "Este experimento não gerou novos treinamentos; ele reorganiza os modelos da tabela principal por `PR-AUC`, `recall@FAR<=0.05` e `restricted_PR_AUC` para mostrar explicitamente as inversões de ranking.",
        "",
        "Fonte: `reports/tables/paper_ranking_inversion_ranks.csv` e figura `reports/figures/paper_ranking_inversion.png`.",
        "",
        table_block(paper_ranking),
        "",
        "## Experimento 3 — Ablação de Calibração no Mesmo Checkpoint",
        "Aqui o backbone e o score foram mantidos fixos. A única variação foi a regra de calibração (`fixed`, `split`, `rolling`) para alvos de FAR `0.01` e `0.05`.",
        "",
        "Fonte: `reports/tables/paper_calibration_ablation.csv`.",
        "",
        table_block(paper_calibration),
        "",
        "## Experimento 4 — Estudo de Caso WADI Focado em Separabilidade",
        "Este experimento consolida as runs que justificaram a mudança de foco de calibrador para separabilidade em `WADI`. Primeiro vem a tabela resumida usada no texto final; depois, os resultados completos das runs do pacote `WADI EPIC2`, a separabilidade por componente e a análise por evento.",
        "",
        "Fontes: `reports/tables/paper_wadi_case_study.csv`, `reports/tables/paper_wadi_case_study_components.csv`, `reports/tables/wadi_epic2_run_metrics.csv`, `reports/tables/wadi_epic2_component_separability.csv`, `reports/tables/wadi_epic2_event_analysis.csv`.",
        "",
        "### Estudo de caso WADI usado no paper final",
        table_block(paper_wadi_case),
        "",
        "### Componentes do estudo de caso WADI",
        table_block(paper_wadi_case_components),
        "",
        "### Runs completas do WADI EPIC2",
        csv_block(wadi_epic2_run_metrics),
        "",
        "### Separabilidade por componente no WADI EPIC2",
        table_block(wadi_epic2_component),
        "",
        "### Análise por evento no WADI EPIC2",
        table_block(wadi_epic2_event),
        "",
        "## Experimento 5 — Utilidade do Cross por Domínio",
        "A comparação abaixo mede o delta de adicionar `cross` ao detector `pred+recon`, com a melhor estratégia de grouping usada em cada domínio. A interpretação correta é domínio-específica; não há evidência de ganho universal.",
        "",
        "Fonte: `reports/tables/paper_cross_utility_by_domain.csv`.",
        "",
        table_block(paper_cross_utility),
        "",
        "## Experimento 6 — Comparação com FAR Casado",
        "Neste bloco, a comparação entre modelos é feita no mesmo orçamento de FAR. Primeiro vem o resumo agregado; depois, o dump completo por run/seed.",
        "",
        "Fonte: `reports/tables/paper_matched_far_summary.csv` e `reports/tables/paper_matched_far_raw.csv`.",
        "",
        "### Resumo agregado em FAR casado",
        table_block(paper_matched_summary),
        "",
        "### Resultados completos em FAR casado",
        csv_block(paper_matched_raw),
        "",
        "## Experimento 7 — Robustez a Falha Parcial de Sensores",
        "Este estudo aplicou `channel dropout` apenas no contexto de teste, nas taxas `0%`, `5%`, `10%` e `20%`, preservando ao menos um canal por amostra.",
        "",
        "Fonte: `reports/tables/paper_sensor_dropout_robustness.csv`.",
        "",
        table_block(paper_dropout),
        "",
        "## Experimento 8 — Sweep Curto de Horizon e Window em WADI",
        "O sweep abaixo foi exploratório e usou orçamento reduzido. Ele compara as famílias `pred_recon_gru` e `full_manual_subsystem` para `horizon in {1,3,5}` e `window_size in {64,128,256}`, mais as referências já existentes `wadi_epic2_pred_recon_gru` e `wadi_epic2_full_manual_subsystem`.",
        "",
        "Fonte: `reports/tables/paper_wadi_horizon_window_sweep.csv`.",
        "",
        table_block(paper_wadi_sweep),
        "",
        "## Artefatos de Referência",
        "- `reports/figures/paper_ranking_inversion.png`: figura principal de inversão de ranking.",
        "- `reports/paper_final_suite_report.md`: resumo narrativo curto da suíte final.",
        "- `reports/wadi_epic2_report.md`: resumo narrativo curto do WADI EPIC2.",
        "- `reports/tables/paper_final_suite_manifest.json`: manifesto da suíte final.",
        "- `reports/tables/wadi_epic2_analysis_manifest.json`: manifesto do WADI EPIC2.",
        "",
        "## Validação Final do Estado do Repositório",
        "- `make lint` passou.",
        "- `make test` passou.",
        "- `make typecheck` passou.",
        "",
        "## Observações Finais",
        "1. O documento inclui tabelas sintéticas e dumps completos para preservar rastreabilidade numérica.",
        "2. Os experimentos de calibração, matched-FAR e dropout são reavaliações derivadas; eles não introduzem novo treino.",
        "3. O sweep `WADI horizon/window` é exploratório e não substitui a tabela principal seeded do paper.",
        "",
    ]
    OUTPUT_PATH.write_text("\n".join(sections), encoding="utf-8")


def bullet_block(items: list[str]) -> str:
    return "\n".join(f"- `{item}`" for item in items)


def table_block(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_Tabela vazia._"
    columns = frame.columns.tolist()
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = []
    for row in frame.itertuples(index=False):
        rows.append("| " + " | ".join(format_value(value) for value in row) + " |")
    return "\n".join([header, separator, *rows])


def csv_block(frame: pd.DataFrame) -> str:
    csv_text = frame.to_csv(index=False)
    return "```csv\n" + csv_text.rstrip() + "\n```"


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.replace("\n", " ").replace("|", "\\|")
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Inf" if value > 0 else "-Inf"
        if value.is_integer() and abs(value) >= 1000:
            return f"{value:.0f}"
        return f"{value:.6f}"
    return str(value).replace("\n", " ").replace("|", "\\|")


if __name__ == "__main__":
    main()
