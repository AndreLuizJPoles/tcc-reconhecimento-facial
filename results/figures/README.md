# Figuras comparativas da verificação 1:1

As figuras de CPU e GPU ficam em pastas separadas e **nunca são misturadas** em um mesmo gráfico ou tabela. Cada pasta contém os 4 PNG 300 DPI (fundo branco, rótulos em português, sem título interno) e os resumos `comparison_summary.csv` / `comparison_summary.md` com o campo **Dispositivo** declarado.

| Pasta | Dispositivo | Provider efetivo nos JSON | Rodada |
|---|---|---|---|
| `cpu/` | CPU | `cpu` (ArcFace), `cpu (CPUExecutionProvider)` (AuraFace) | Resultados publicados na PR 6, em `results/verification/` |
| `gpu/` | GPU | `cuda (CUDAExecutionProvider, CPUExecutionProvider)` | Rodada independente em CUDA, mesmos `.bin` e protocolo |

Ambas usam o mesmo protocolo: 5 benchmarks (`lfw`, `cfp_fp`, `agedb_30`, `calfw`, `cplfw`), 10-fold, `--flip --roc --batch-size 64 --n-folds 10`, ArcFace e AuraFace. Não há métrica de eficiência: o tempo de parede da verificação não entra nas figuras.

## Concordância CPU x GPU

| Métrica | Maior diferença observada |
|---|---|
| Acurácia média | 0,0167 pp (CALFW, nos dois modelos); 0,00 pp nos outros 4 benchmarks |
| AUC | 0,0000024 |
| EER | 0,00 pp |
| TAR@FAR 1e-2 / 1e-3 / 1e-4 | 0,00 pp |

`eer_comparison.png` e `tar_at_far_comparison.png` são idênticos pixel a pixel entre as duas pastas; `accuracy_by_benchmark.png` e `roc_comparison.png` diferem só pelo arredondamento float de CALFW e pela envoltória das curvas ROC.

## Como regenerar

```bash
# CPU (ambiente .venv), lê results/verification/<modelo>/
python -m src.main plot-comparison --results-dir results/verification --output-dir results/figures/cpu --device-label cpu --dpi 300

# GPU (ambiente .venv-gpu), após verify --device cuda com --output-dir <pasta>
python -m src.main plot-comparison --results-dir <pasta>/gpu_verification --output-dir results/figures/gpu --device-label gpu --dpi 300
```

Sem `--output-dir`, a CLI escolhe automaticamente `results/figures/cpu/` ou `results/figures/gpu/` a partir do provider efetivo gravado nos JSON. `--device-label` força o rótulo nos resumos CSV/MD.
