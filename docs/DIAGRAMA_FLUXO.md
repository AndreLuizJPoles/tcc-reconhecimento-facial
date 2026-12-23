# Diagrama de fluxo do pipeline

Visão geral do caminho dos dados, da CLI até os relatórios e a auditoria de fairness. O campo `device` registrado nas saídas é o **provider efetivo** (`getattr(extractor, "device_info", None)` ou fallback), não apenas o valor pedido em `--device`.

```mermaid
flowchart TD
    CLI["CLI: python -m src.main<br/>ou python main.py"] --> ARGS["parse_args<br/>--model, --device, --adapter, --face-index"]
    ARGS --> RD["resolve_device(device, ctx_id, providers)<br/>cpu | cuda | auto"]
    RD --> GE["get_embedder(model_name, adapter, ctx_id, providers)"]

    GE --> ARC["ArcFaceExtractor<br/>buffalo_l (SCRFD + ArcFace)"]
    GE --> AURA["AuraFaceExtractor<br/>YuNet + glintr100.onnx"]
    GE --> ADAPT["AdaptedArcFaceExtractor<br/>ArcFace + LinearAdapter (.pt)"]
    GE --> STUB["CosFaceExtractor<br/>stub (NotImplementedError)"]

    ARC & AURA & ADAPT --> EXT["FaceEmbedder<br/>extract (detect + align + embed L2)<br/>embed_aligned (faces .bin alinhadas, sem detector)"]

    EXT --> MF["Política multi-face"]
    MF --> MF_CLI["CLI: --face-index explícito<br/>(sem seleção silenciosa)"]
    MF --> MF_AUD["Auditorias: --multi-face-policy"]
    MF_AUD --> MF1["largest: maior área XYXY<br/>(x2-x1)*(y2-y1), desempate det_score"]
    MF_AUD --> MF2["confidence: maior det_score<br/>desempate por área"]
    MF_AUD --> MF3["skip / error: ignora ou aborta"]

    MF_CLI --> CMD["Comandos"]
    CMD --> V["verify (1:1 .bin)"]
    CMD --> E["evaluate (1:N LFW)"]
    CMD --> EN["enroll (galeria local)"]
    CMD --> ID["identify (consulta vs índice)"]
    CMD --> TA["train-adapter (LinearAdapter)"]

    V --> OUT["Relatórios<br/>results/verification/&lt;modelo&gt;/<br/>results/metrics.csv<br/>results/evaluation_*.json/.csv<br/>results/identification*.json/.png"]
    E --> OUT
    EN --> OUT
    ID --> OUT
    TA --> OUT

    GE --> DEV["device/provider efetivo<br/>extractor.device_info ou fallback<br/>ex.: cuda (CUDAExecutionProvider, CPUExecutionProvider)"]
    DEV --> OUT
    DEV --> FAIR

    DATA["Entrada das auditorias<br/>CSV demográfico + imagens<br/>--csv / --gallery-csv / --query-csv, --base-dir"] --> FAIR["Auditoria de fairness<br/>tests/fairness_audit/"]
    MF --> FAIR
    FAIR --> F1["audit_global.py<br/>ROC, EER, FAR/FRR"]
    FAIR --> F2["audit_demographic.py<br/>FAR/FRR/EER por grupo + disparidades"]
    FAIR --> F3["audit_thresholds.py<br/>threshold por grupo p/ FAR alvo"]
    FAIR --> F4["audit_1toN.py<br/>rank-1 closed-set, open-set, FAR"]

    DATA --> GRULE["Regra RC9: impostores cruzados<br/>atribuídos a group1 e group2"]
    GRULE --> F2
    GRULE --> F3

    F1 & F2 & F3 & F4 --> POL["Registro por execução<br/>device efetivo + multi_face_policy<br/>+ contagens no_face / multi_face / used"]
    POL --> FAIR_OUT["results/fairness_audit/*<br/>(gitignored)"]
```

## Notas de leitura

- `--device`: `cpu` fixa `CPUExecutionProvider`; `cuda` exige `CUDAExecutionProvider`; `auto` usa CUDA se disponível e cai para CPU com aviso. No ArcFace, vira `ctx_id` (-1 CPU, 0 GPU).
- Política padrão nas auditorias 1/2/3: `confidence` (mantém a detecção de maior `det_score`, conforme comentário humano em `audit_global.py`); no 1:N: `largest` (maior área da bbox XYXY, desempate por `det_score`).
- No CLI principal, imagens com mais de uma face exigem `--face-index` explícito (não há seleção silenciosa).
- `device_info` não existe em extratores mockados ou stubs; nesses casos o relatório usa o fallback (`--device` pedido ou `auto`).
