# Resultados reais da auditoria de verificação 1:1 — ArcFace e AuraFace, CPU e GPU

**Escopo:** avaliação **tecnológica** (`pares estáticos 1:1`) de dois modelos reais em duas condições de dispositivo (CPU e GPU), com os 5 gráficos P0 e as métricas estatísticas de `tests/fairness_audit/`.
**Não é** avaliação operacional e **não declara conformidade** com ISO/IEC 19795-6:2012 nem ISO/IEC 19795-10:2024 (ver [§ Conformidade](#conformidade-com-as-normas-e-a-resolução-cndh-nº-172025)).

---

## 1. O que foi medido (dados reais, sem download adicional)

- **Modelos e pesos locais:**
  - `ArcFace` — `~/.insightface/models/buffalo_l/w600k_r50.onnx` via `src/embedders/arcface.py` (InsightFace `FaceAnalysis`, detector `det_10g.onnx`).
  - `AuraFace` — `Models/glintr100.onnx` via `src/embedders/auraface.py` (`embed_aligned`, sem detector).
- **Dispositivos e ambiente:** CPU (`CPUExecutionProvider`) e GPU com `CUDAExecutionProvider` efetivo confirmado no `_run_info.txt` de cada execução; `onnxruntime.preload_dlls()` carrega as DLLs CUDA no Windows. **Precisa trocar de ambiente para GPU?** Sim, se o `python` usado tiver `onnxruntime` só CPU: nesta máquina o `python` do PATH e `.venv` oferecem apenas `CPUExecutionProvider`, enquanto `.venv-gpu` oferece `CUDAExecutionProvider` (com `cublasLt64_13.dll` do pacote NVIDIA instalado). O `gen_real_audit.py` detecta isso e **redireciona automaticamente para `.venv-gpu`** quando GPU é pedida; também falha explicitamente em vez de rotular CPU como GPU. Diagnóstico: `python tests/fairness_audit/gen_real_audit.py --check-env`.
- **Dados:** 5 benchmarks 1:1 já alinhados em 112×112 (`data/verification/<benchmark>.bin`, formato `(bins, issame_list)`).
  - Amostragem determinística (`seed=42`): **2500 pares genuínos** + **2500 pares impostores intra-benchmark** = **5000 pares** (1000 pares por benchmark), **10000 imagens** únicas.
  - Similaridade: produto interno entre embeddings L2 normalizados (equivalente à similaridade de cosseno); **`flip=False`** em ambos os modelos; sem detector (faces já alinhadas).
  - Os `.bin` não trazem identidade de sujeito, então `identity1 = identity2 = <benchmark>_p<pair_idx>` identifica cada par como unidade amostral: o bootstrap por identidade equivale a reamostrar **pares completos** com reposição, preservando as duas imagens do par (PR 7).
- **Limiar único global:** o EER global calculado sobre todos os pares daquela combinação modelo/dispositivo; política declarada em `_run_info.txt` (`threshold_policy: unico_global`).
- **Incerteza:** IC 95% por bootstrap (`n_bootstrap=300`, `seed=42`) reamostrando os pares completos via `identity1`/`identity2`, mais intervalo de Wilson (1, n) para taxas zero em FMR/FN; `alpha=0.05`.
- **Resolução estatística (A8):** com `n_impostores_intra=2500`, a menor taxa empiricamente observável é `1/n = 4.00e-04` e o limite superior de 95% com 0 erros é `min_resolvable_far = 1 − 0.05^(1/n) = 1.20e-03` (`≈ 3/n = 1.20e-03`). O alvo de referência `target_far=0.0001` está **abaixo da resolução da amostra e não é estimável** quando menor que `min_resolvable_far`; a curva `_threshold_curves.png` mostra explicitamente essa faixa e o `_run_info.txt` registra `min_resolvable_far`.

### ⚠️ Sobre "grupos": não há rótulos demográficos nesta máquina

Não existem colunas de sexo, raça/cor, idade auto-declarada nem arquivos de *ground truth* demográfico no repositório ou no disco local. A ISO/IEC 19795-10:2024 §5.2.1 **desaconselha inferir pertencimento demográfico diretamente da amostra biométrica** — fazer isso geraria correlações espúrias e violaria a exigência de *ground truth* associado ao sujeito (§5.2.2.1: auto-relato ou DNA quando sexo é incluído).

Por isso, **os "grupos" destes resultados são as condições de verificação dos benchmarks**, não grupos demográficos:

| Condição (`group`) | Característica |
|---|---|
| `lfw` | Labeled Faces in the Wild (variação de pose/expressão/idade em ambiente aberto) |
| `cfp_fp` | CFP-FP (faces de perfil / frontais — dificuldade de pose) |
| `agedb_30` | AgeDB-30 (diferença mínima de 30 anos entre as imagens do par) |
| `calfw` | CALFW (variação de idade em condições menos restritas que AgeDB) |
| `cplfw` | CPLFW (pose + idade combinados) |

A mesma infraestrutura estatística e os mesmos 5 gráficos servem para auditoria demográfica assim que um CSV com `group1,group2,identity1,identity2,label,similarity` e `label_provenance` (auto-relato) for fornecido; até lá, **qualquer conclusão sobre populações vulneráveis ou sobre o Brasil é inadmissível** (Resolução CNDH nº 17/2025, art. 6º).

---

## 2. Conformidade com as normas e a Resolução CNDH nº 17/2025

A Resolução CNDH nº 17/2025, art. 4º §1º, sugere adotar **ISO/IEC 19795-6:2012** e **ISO/IEC 19795-10:2024** como referência para demonstração científica de eficácia (e §2º recomenda testes conduzidos/validados por terceira parte). A análise documental completa está em [relatorio_resourcer_iso19795](./relatorio_resourcer_iso19795.md).

| Norma / exigência | Situação nesta entrega | O que falta para conformidade |
|---|---|---|
| **19795-6:2012, Cláusula 6** (teste operacional: planejamento, população, ground truth independente, taxa de aceitação/rejeição no limiar operacional, throughput 6.4.1, FTE 6.4.2, relatório Anexo G, registros 6.6) | **Cobertura parcial de conceitos de métrica e reporte** — FAR/FRR/EER intra-benchmark, `n` explícito, IC 95%, dispositivo efetivo, semente, política de limiar, CSV de scores | Não é teste operacional: não há câmera/fluxo, *ground truth* independente em operação, tempo de transação, FTE, FTA, taxa de aceitação/rejeição sem *ground truth*, plano pré-registrado, desvios/exclusões nem relatório no formato Anexo G. A curva DET aqui é **reprocessamento offline de pares**, não curva de operação (nota §6.4.3.2) |
| **19795-10:2024, Cláusulas 5–7** (DPM FPD/FND, >2 grupos MXOG/Gini/AEM, deslocamento de score, incerteza 6.10, FTE/FTA/tempo 6.7, plano 5.1, relato 7.1–7.6, *ground truth* demográfico 5.2.1) | **Cobertura parcial das quantidades calculáveis sobre pares estáticos** — FMR/FNMR intra-grupo separados de inter-grupo, FPD/FND (diferença + razão, sem `inf`) com IC, Gini e MXOG com Wilson para zeros, deslocamento de score, IC 95%, `*_scores.csv`, `*_run_info.txt` | **Sem AEM** (Anexo B não verificado no texto normativo oficial), **FTE/FTA e tempo de transação não medidos**, **sem *ground truth* demográfico** (os grupos são condições de benchmark), sem plano estatístico pré-registrado/tamanho amostral/potência, sem variáveis interseccionais, sem validação por terceira parte |
| **Resolução CNDH 17/2025** (art. 4º §1º, §2º; art. 6º) | Fornece evidência tecnológica reprodutível e transparente sobre dois modelos em CPU/GPU | Não substitui relatório público de impacto sobre populações vulneráveis, nem validação independente por terceira parte |

**Veredito:** **cobertura parcial, NÃO conformidade formal com nenhuma das duas normas.** Nenhum resultado desta pasta deve ser citado no TCC como "conforme à ISO/IEC 19795-6:2012" ou "conforme à ISO/IEC 19795-10:2024".

---

## 3. Como ler os 5 gráficos P0 (presentes em cada uma das pastas)

Todos os PNGs são gerados a 300 DPI por `tests/fairness_audit/fairness_plots.py` com o mesmo `threshold` do limiar único global da combinação.

1. **`*_det.png` — curva DET por condição (escala probit)**
   - Eixo X = FMR (falso positivo), eixo Y = FNMR (falso negativo), ambos em escala probit `Φ⁻¹`, com ticks anotados em probabilidade (0,1%; 1%; 5%…). Preserva resolução na cauda de baixas taxas, onde o ROC comprime tudo.
   - Curva por condição de verificação + curva global; marcadores no limiar único e `n_genuine`/`n_impostor` na legenda.
   - **Ressalva:** taxas 0 ou 1 recebem clipping derivado de `n` (`1/(2·n_gen)` e `1 − 1/(2·n_imp)`), declarado no gráfico; 0 erros observados **não** significa FAR nula (limite superior 95% ≈ `3/n`). É curva de reprocessamento *offline*, não curva operacional 19795-6 §6.4.3.2.

2. **`*_score_distributions.png` — distribuição de scores (`mated` e `non-mated`)**
   - Histograma/densidade da similaridade de cosseno por condição, separando pares genuínos (`label=1`) e impostores intra-condição (`label=0`), com a linha vertical do limiar.
   - Mostra **deslocamento de distribuição** (conceito 19795-10 §3.4–3.6, §6.9, §7.5), não apenas caudas; mediana/IQR e resumo de deslocamento também exportados em `*_score_shift.csv`.
   - **Ressalva:** diferença entre condições é *differential performance*, não prova de viés discriminatório nem de causalidade — pose, idade, compressão e iluminação são confundidores.

3. **`*_forest_ci.png` — forest plot de taxas e disparidades com IC 95%**
   - Painéis separados: **esquerda** = taxas (`FMR_intra`, `FNMR_intra`, `EER_intra` por condição) e diferenças FPD/FND, com referência neutra `0`; **direita** = razões máx/mín, com referência neutra `1`. Razão não estimável (denominador 0) aparece como tal, nunca `∞` nem ponto inventado.
   - ICs por bootstrap de pares (`seed=42`, `n_bootstrap=300`) e Wilson para taxas zero; `n` anotado por linha.
   - **Ressalva:** ICs largos refletem o tamanho amostral de 1000 pares/condição; sobreposição de ICs não é teste formal de equivalência.

4. **`*_confusion_heatmap.png` — matriz `group1 × group2` de FMR**
   - Diagonal = **FMR intra-condição** (usada nas métricas de equidade, conforme NIST IR 8429 §2); fora da diagonal = **FMR inter-condição** (mantido separado, sem misturar na equidade).
   - Escala log10, `n_imp` e limite superior (3/n) anotados nas células sem erro.

5. **`*_threshold_curves.png` — FAR e FRR vs limiar**
   - Curvas de FAR (impostores intra-condição) e FRR (genuínos) ao variar o limiar, com a linha do `target_far=0.0001` e a faixa de resolução mínima `≈ 1/n … 3/n`.
   - Mostra explicitamente se `target_far` está **abaixo da resolução** de `n_imp=2500`; não se plota "FAR = 0" como sucesso.

---

## 4. Resultados reais consolidados

### 4.1 Visão geral (4 combinações)

| Modelo / dispositivo | Provider efetivo | Limiar (EER global) | EER global | FMR intra (global) | FNMR intra (global) | Espalhamento FMR (pp) | Razão FMR máx/mín | Espalhamento FNMR (pp) | Razão FNMR máx/mín | Tempo embedding |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ArcFace / CPU | `cpu (CPUExecutionProvider)` | 0.1219 | 3.720% | 3.720% | 3.680% | 2.800 | 2.40 | 7.400 | não estimável | 327.9 s |
| ArcFace / GPU | `cuda (CUDAExecutionProvider, CPUExecutionProvider)` | 0.1221 | 3.680% | 3.680% | 3.680% | 2.600 | 2.30 | 7.400 | não estimável | 15.3 s |
| AuraFace / CPU | `cpu (CPUExecutionProvider)` | 0.1775 | 5.680% | 5.680% | 5.800% | 7.800 | 3.79 | 11.400 | 29.50 | 596.5 s |
| AuraFace / GPU | `cuda (CUDAExecutionProvider, CPUExecutionProvider)` | 0.1775 | 5.720% | 5.720% | 5.800% | 7.800 | 3.79 | 11.400 | 29.50 | 25.4 s |

### 4.2 FMR intra-condição no limiar único (EER global)

| Condição | ArcFace / CPU | ArcFace / GPU | AuraFace / CPU | AuraFace / GPU |
|---|---:|---:|---:|---:|
| `lfw` | 2.000% | 2.000% | 2.800% | 2.800% |
| `cfp_fp` | 3.000% | 3.000% | 2.800% | 2.800% |
| `agedb_30` | 4.600% | 4.600% | 4.600% | 4.600% |
| `calfw` | 4.800% | 4.600% | 10.600% | 10.600% |
| `cplfw` | 4.200% | 4.200% | 7.600% | 7.800% |

### 4.3 FNMR intra-condição no limiar único (EER global)

| Condição | ArcFace / CPU | ArcFace / GPU | AuraFace / CPU | AuraFace / GPU |
|---|---:|---:|---:|---:|
| `lfw` | 0.000% | 0.000% | 0.400% | 0.400% |
| `cfp_fp` | 4.200% | 4.200% | 6.800% | 6.800% |
| `agedb_30` | 0.600% | 0.600% | 3.400% | 3.400% |
| `calfw` | 6.200% | 6.200% | 6.600% | 6.600% |
| `cplfw` | 7.400% | 7.400% | 11.800% | 11.800% |

### 4.4 EER intra-condição (contexto, não manchete operacional)

| Condição | ArcFace / CPU | ArcFace / GPU | AuraFace / CPU | AuraFace / GPU |
|---|---:|---:|---:|---:|
| `lfw` | 0.600% | 0.600% | 1.000% | 1.000% |
| `cfp_fp` | 3.000% | 3.000% | 6.400% | 6.400% |
| `agedb_30` | 1.000% | 1.000% | 4.000% | 4.000% |
| `calfw` | 5.400% | 5.400% | 6.800% | 6.800% |
| `cplfw` | 7.000% | 7.000% | 8.800% | 9.000% |

### 4.5 Equidade entre as condições (>2 grupos: 19795-10 §6.5.2/§6.5.3)

| Modelo / dispositivo | ArcFace / CPU | ArcFace / GPU | AuraFace / CPU | AuraFace / GPU |
|---|---:|---:|---:|---:|
| FMR_intra — Gini | 0.1548 | 0.1478 | 0.2873 | 0.2881 |
| FMR_intra — MXOG | 1.3557 | 1.3103 | 2.1511 | 2.1400 |
| FMR_intra — Média geométrica | 0.0354 | 0.0351 | 0.0493 | 0.0495 |

| Modelo / dispositivo | ArcFace / CPU | ArcFace / GPU | AuraFace / CPU | AuraFace / GPU |
|---|---:|---:|---:|---:|
| FNMR_intra — Gini | 0.4435 | 0.4435 | 0.3614 | 0.3614 |
| FNMR_intra — MXOG | 5.5852 | 5.5852 | 3.1651 | 3.1651 |
| FNMR_intra — Média geométrica | 0.0132 | 0.0132 | 0.0373 | 0.0373 |

> Menor Gini e menor MXOG indicam menor concentração de erro. Zeros são substituídos pelo limite inferior de Wilson `(1, n)` — o menor valor estatisticamente sustentável — e não por `ε` arbitrário; quando não há `n`, o valor é reportado como `não estimável`.

### 4.6 Deslocamento de scores (mated vs non-mated, por condição)

| Modelo / dispositivo | Condição | Mediana mated (IQR) | Mediana non-mated (IQR) | Δ mediana [IC 95%] |
|---|---|---:|---:|---:|
| ArcFace / CPU | `agedb_30` | 0.4901 (0.1246) | 0.0072 (0.0795) | +0.4829 [+0.4701, +0.4987] |
| ArcFace / CPU | `calfw` | 0.5583 (0.1820) | 0.0046 (0.0878) | +0.5536 [+0.5377, +0.5656] |
| ArcFace / CPU | `cfp_fp` | 0.5062 (0.1660) | 0.0082 (0.0752) | +0.4980 [+0.4786, +0.5138] |
| ArcFace / CPU | `cplfw` | 0.4870 (0.1837) | 0.0065 (0.0862) | +0.4804 [+0.4679, +0.4957] |
| ArcFace / CPU | `lfw` | 0.6834 (0.1277) | 0.0071 (0.0843) | +0.6763 [+0.6670, +0.6913] |
| ArcFace / GPU | `agedb_30` | 0.4901 (0.1247) | 0.0072 (0.0794) | +0.4828 [+0.4701, +0.4987] |
| ArcFace / GPU | `calfw` | 0.5582 (0.1820) | 0.0047 (0.0878) | +0.5535 [+0.5377, +0.5656] |
| ArcFace / GPU | `cfp_fp` | 0.5062 (0.1660) | 0.0082 (0.0752) | +0.4980 [+0.4786, +0.5138] |
| ArcFace / GPU | `cplfw` | 0.4869 (0.1837) | 0.0065 (0.0861) | +0.4804 [+0.4679, +0.4956] |
| ArcFace / GPU | `lfw` | 0.6834 (0.1276) | 0.0071 (0.0843) | +0.6763 [+0.6668, +0.6913] |
| AuraFace / CPU | `agedb_30` | 0.4171 (0.1667) | 0.0613 (0.0890) | +0.3558 [+0.3387, +0.3717] |
| AuraFace / CPU | `calfw` | 0.4869 (0.2086) | 0.0735 (0.0953) | +0.4135 [+0.3933, +0.4278] |
| AuraFace / CPU | `cfp_fp` | 0.3796 (0.1625) | 0.0707 (0.0777) | +0.3089 [+0.2964, +0.3198] |
| AuraFace / CPU | `cplfw` | 0.3868 (0.2144) | 0.0757 (0.0830) | +0.3111 [+0.2923, +0.3294] |
| AuraFace / CPU | `lfw` | 0.6051 (0.1773) | 0.0574 (0.0735) | +0.5477 [+0.5289, +0.5676] |
| AuraFace / GPU | `agedb_30` | 0.4171 (0.1666) | 0.0613 (0.0891) | +0.3558 [+0.3387, +0.3717] |
| AuraFace / GPU | `calfw` | 0.4869 (0.2087) | 0.0734 (0.0952) | +0.4135 [+0.3933, +0.4277] |
| AuraFace / GPU | `cfp_fp` | 0.3796 (0.1625) | 0.0707 (0.0777) | +0.3089 [+0.2964, +0.3198] |
| AuraFace / GPU | `cplfw` | 0.3868 (0.2144) | 0.0757 (0.0830) | +0.3111 [+0.2922, +0.3294] |
| AuraFace / GPU | `lfw` | 0.6052 (0.1774) | 0.0574 (0.0735) | +0.5477 [+0.5289, +0.5676] |

### 4.7 Reproduzibilidade CPU × GPU

| Modelo | Δ máximo de score (CPU vs GPU) | Δ EER (pp) | Pares com decisão divergente no limiar CPU |
|---|---:|---:|---:|
| ArcFace | 1.37e-04 | -0.0400 | 2 (0.04%) |
| AuraFace | 1.89e-04 | +0.0400 | 1 (0.02%) |

> Provider efetivo conferido no `_run_info.txt` de cada execução. Pequenas divergências de ponto flutuante entre CUDA e CPU são esperadas e podem inverter decisões de pares exatamente próximos do limiar (contagem explícita na tabela); por isso o limiar e o EER são reportados **por combinação**, não substituídos entre dispositivos. O tempo de embedding é informativo (lote de faces já alinhadas, sem detector e sem carga controlada — não é *throughput* normativo de 19795-6 §6.4.1 nem duração de transação de 19795-10 §6.7).

---

## 5. O que **NÃO** afirmar a partir destes resultados

- ❌ "Os scripts / o sistema são **conformes** à ISO/IEC 19795-6:2012 ou à ISO/IEC 19795-10:2024." → **Cobertura parcial de conceitos**; não há protocolo operacional, FTE/FTA, tempo de transação, *ground truth* demográfico nem relatório padronizado.
- ❌ "A taxa de erro operacional é FAR = x% / FRR = y%." → São FMR/FNMR de **pares estáticos com *ground truth* de benchmark**; em operação real sem *ground truth* independente, reporta-se taxa de aceitação/rejeição do sistema (19795-6 §5.2, §6.4.3.2).
- ❌ "A curva DET/ROC descreve o desempenho em todos os limiares da operação." → É reprocessamento *offline*; a captura operacional pode parar no limiar e o comportamento do sujeito pode mudar (§6.4.3.2).
- ❌ "FAR = 0 para a condição X" ou "atingimos FAR ≤ 10⁻⁴". → Com `n_imp=2500`, 0 erros implica apenas limite superior 95% ≈ `3/n = 1.20e-03`; alvos abaixo de `min_resolvable_far` são **não mensuráveis** nesta amostra.
- ❌ "Há viés demográfico / racismo algorítmico no Brasil." → Não há rótulos demográficos nem amostra brasileira aqui; as condições são benchmarks 1:1 alinhados, e disparidade medida é *differential performance*, não causalidade ou discriminação intencional.
- ❌ "Raça/etnia/gênero foram inferidos da face." → Vedado pela lógica da 19795-10 §5.2.1; demografia exige *ground truth* associado ao sujeito (auto-relato/DNA, §5.2.2.1).
- ❌ "AUC/EER comprovam equivalência entre modelos/condições." → AUC integral pode inverter a ordenação na região de baixo FMR; usar DET + erro a FAR fixo + ICs.
- ❌ "Este tempo de embedding é o throughput do sistema." → É tempo de processamento em lote de faces já alinhadas, sem detector e sem carga controlada; não mede transação completa.

---

## 6. Arquivos por combinação

Cada pasta `results/fairness_audit/<modelo>_<device>/` contém:
`*_scores.csv` (todos os pares e scores reais), `*_fmr_matrix.csv`, `*_ci.csv`, `*_metrics.csv`, `*_score_shift.csv`, `*_disparities.csv`, `*_equitability.csv` (e `*_FMR_intra_equitability.csv`, `*_FNMR_intra_equitability.csv`), `*_summary.json`, `*_run_info.txt` e os **5 PNGs P0** (`*_det.png`, `*_score_distributions.png`, `*_forest_ci.png`, `*_confusion_heatmap.png`, `*_threshold_curves.png`).

### `arcface_cpu/` (16 arquivos)

- `audit_arcface_cpu_FMR_intra_equitability.csv`
- `audit_arcface_cpu_FNMR_intra_equitability.csv`
- `audit_arcface_cpu_ci.csv`
- `audit_arcface_cpu_confusion_heatmap.png`
- `audit_arcface_cpu_det.png`
- `audit_arcface_cpu_disparities.csv`
- `audit_arcface_cpu_equitability.csv`
- `audit_arcface_cpu_fmr_matrix.csv`
- `audit_arcface_cpu_forest_ci.png`
- `audit_arcface_cpu_metrics.csv`
- `audit_arcface_cpu_run_info.txt`
- `audit_arcface_cpu_score_distributions.png`
- `audit_arcface_cpu_score_shift.csv`
- `audit_arcface_cpu_scores.csv`
- `audit_arcface_cpu_summary.json`
- `audit_arcface_cpu_threshold_curves.png`

### `arcface_gpu/` (16 arquivos)

- `audit_arcface_gpu_FMR_intra_equitability.csv`
- `audit_arcface_gpu_FNMR_intra_equitability.csv`
- `audit_arcface_gpu_ci.csv`
- `audit_arcface_gpu_confusion_heatmap.png`
- `audit_arcface_gpu_det.png`
- `audit_arcface_gpu_disparities.csv`
- `audit_arcface_gpu_equitability.csv`
- `audit_arcface_gpu_fmr_matrix.csv`
- `audit_arcface_gpu_forest_ci.png`
- `audit_arcface_gpu_metrics.csv`
- `audit_arcface_gpu_run_info.txt`
- `audit_arcface_gpu_score_distributions.png`
- `audit_arcface_gpu_score_shift.csv`
- `audit_arcface_gpu_scores.csv`
- `audit_arcface_gpu_summary.json`
- `audit_arcface_gpu_threshold_curves.png`

### `auraface_cpu/` (16 arquivos)

- `audit_auraface_cpu_FMR_intra_equitability.csv`
- `audit_auraface_cpu_FNMR_intra_equitability.csv`
- `audit_auraface_cpu_ci.csv`
- `audit_auraface_cpu_confusion_heatmap.png`
- `audit_auraface_cpu_det.png`
- `audit_auraface_cpu_disparities.csv`
- `audit_auraface_cpu_equitability.csv`
- `audit_auraface_cpu_fmr_matrix.csv`
- `audit_auraface_cpu_forest_ci.png`
- `audit_auraface_cpu_metrics.csv`
- `audit_auraface_cpu_run_info.txt`
- `audit_auraface_cpu_score_distributions.png`
- `audit_auraface_cpu_score_shift.csv`
- `audit_auraface_cpu_scores.csv`
- `audit_auraface_cpu_summary.json`
- `audit_auraface_cpu_threshold_curves.png`

### `auraface_gpu/` (16 arquivos)

- `audit_auraface_gpu_FMR_intra_equitability.csv`
- `audit_auraface_gpu_FNMR_intra_equitability.csv`
- `audit_auraface_gpu_ci.csv`
- `audit_auraface_gpu_confusion_heatmap.png`
- `audit_auraface_gpu_det.png`
- `audit_auraface_gpu_disparities.csv`
- `audit_auraface_gpu_equitability.csv`
- `audit_auraface_gpu_fmr_matrix.csv`
- `audit_auraface_gpu_forest_ci.png`
- `audit_auraface_gpu_metrics.csv`
- `audit_auraface_gpu_run_info.txt`
- `audit_auraface_gpu_score_distributions.png`
- `audit_auraface_gpu_score_shift.csv`
- `audit_auraface_gpu_scores.csv`
- `audit_auraface_gpu_summary.json`
- `audit_auraface_gpu_threshold_curves.png`


### Reprodutibilidade

A partir da raiz do projeto (sem download; usa apenas os `.bin` e os pesos locais):

```powershell
# Diagnostico de ambiente (mostra interpretador, onnxruntime e providers)
python tests/fairness_audit/gen_real_audit.py --check-env

# Todas as 4 combinacoes reais + este .MD (~15 min em CPU + GPU)
# Funciona com o python do PATH: o script redireciona automaticamente para .venv-gpu quando GPU e pedida
python tests/fairness_audit/gen_real_audit.py

# Se quiser escolher o ambiente explicitamente (equivalente ao comando acima nesta maquina):
.venv-gpu\Scripts\python.exe tests/fairness_audit/gen_real_audit.py

# Somente CPU (funciona em qualquer ambiente com onnxruntime CPU, sem GPU/CUDA):
python tests/fairness_audit/gen_real_audit.py --devices cpu

# Exemplo rapido, só AuraFace na GPU e 20 pares por benchmark (nao substitui os resultados completos)
python tests/fairness_audit/gen_real_audit.py --models auraface --devices gpu --n-genuine-per-bench 10 --n-impostor-per-bench 10 --output results/fairness_audit/teste_rapido

# Auditoria com CSV proprio (colunas group1,group2,identity1,identity2,label,similarity)
python tests/fairness_audit/audit_demographic.py --csv <seu_csv> --output results/fairness_audit/<prefixo> --model arcface --device cpu
```

**Ambiente para GPU, em resumo:** o `python` do PATH e `.venv` rodam só CPU (`CPUExecutionProvider`); `.venv-gpu` roda CPU e GPU (`CUDAExecutionProvider`, RTX 5060, driver 617.14). Não é preciso ativar manualmente o `.venv-gpu` para o comando padrão, porque o script faz o redirecionamento; se `.venv-gpu` não existir ou CUDA não estiver disponível, o script avisa e falha em vez de gerar resultado GPU falso.

Opções principais: `--models arcface auraface`, `--devices cpu gpu`, `--benchmarks lfw cfp_fp agedb_30 calfw cplfw`, `--n-genuine-per-bench`, `--n-impostor-per-bench`, `--seed`, `--bootstrap-seed`, `--n-bootstrap`, `--target-far`, `--batch-size`, `--output`, `--no-md`, `--check-env`.

**Última observação sobre o limiar:** o valor reportado é o EER global de cada combinação, calculado sobre os mesmos pares reais; os CSVs `_scores.csv` permitem recalcular qualquer limiar, FMR/FNMR e IC sem re-executar os modelos.
