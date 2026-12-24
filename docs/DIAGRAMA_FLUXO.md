# Diagrama de fluxo do pipeline

Duas visões curtas: o caminho dos dados na CLI e o caminho das auditorias de fairness. Os detalhes de `--device` e providers efetivos, `--face-index` e políticas multi-face ficam no [README](../README.md), em [GUIA_TESTES_DATASETS.md](GUIA_TESTES_DATASETS.md) e em [tests/fairness_audit/README.MD](../tests/fairness_audit/README.MD).

## A. Preparação, inferência e relatórios

```mermaid
flowchart TD
    CLI["CLI: python -m src.main<br/>--model, --device, --adapter"] --> ARGS["resolve_device + get_embedder<br/>--device pedido"]
    ARGS --> EMB["FaceEmbedder<br/>extract (detect + align + embed L2)<br/>ou embed_aligned (.bin, sem detector)"]
    PREP["prepare-lfw / prepare-verification"] --> SPLITS["splits.json e .bin locais"]
    SPLITS -->|"treino / val / teste"| CMD["verify 1:1<br/>evaluate 1:N<br/>enroll<br/>identify<br/>train-adapter"]
    SPLITS --> ENTRADA["Imagens, galeria ou pares alinhados"]
    ENTRADA --> EMB
    EMB --> CMD
    EMB -->|"device efetivo (device_info)"| OUT["Relatórios JSON / CSV / PNG"]
    CMD --> OUT
```

## B. Auditorias de fairness e calibração de threshold

```mermaid
flowchart TD
    CSV["CSV demográfico + imagens"] --> PAIRS["Pares: genuínos e impostores cruzados (RC9)"]
    PAIRS --> AUDITS["Auditorias: global, demográfico, 1:N, thresholds"]
    AUDITS --> EXT["Extrator com política multi-face<br/>e device efetivo"]
    EXT --> METRICS["FAR/FRR, EER, rank-1, disparidades<br/>e contagens no_face / multi_face / used"]
    METRICS --> OUT["Resultados de fairness (gitignored)"]
    AUDITS --> TH["audit_thresholds.py<br/>threshold por grupo p/ FAR alvo"]
    TH -->|"threshold calibrado"| USE["evaluate / identify"]
```
