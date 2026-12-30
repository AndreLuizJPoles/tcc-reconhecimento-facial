# Auditoria de fairness (Viés Demográfico) — conceitos ISO/IEC 19795

**Escopo e não conformidade:** os quatro scripts abaixo são **avaliações TECNOLÓGICAS / cenário de pares e galerias estáticas**, reprocessadas fora de linha. Reutilizam conceitos de métrica e reporte da ISO/IEC 19795-6:2012 e da ISO/IEC 19795-10:2024, mas **NÃO são conformes** à 19795-6:2012 (falta protocolo operacional da Cláusula 6: ground truth independente, taxa de aceitação/rejeição sem ground truth, FTE/FTA, tempo de transação, desvios e relatório Anexo G) **nem** à 19795-10:2024 (falta plano pré-registrado, potência/tamanho amostral, FTE/FTA e throughput por grupo, relatório padronizado das Cláusulas 5 a 7). Não use estes resultados como evidência de conformidade nem como relatório público de impacto.

**Limitações declaradas (não implementado / não medido):**
- **AEM (*aggregate equitability measure*, Anexo B da ISO/IEC 19795-10:2024): NÃO foi implementada**, porque o texto normativo integral do Anexo B não foi verificado. Gini e MXOG são reportados como resumo de equidade, sem substituir AEM.
- **FTE (falha de enrolamento) e FTA (falha de aquisição em transação) reais: NÃO medidos.** As contagens `no_face`/`multi_face` vêm da extração em imagens já coletadas e não são FTE nem FTA.
- **Tempo de processamento / throughput por grupo: NÃO medido.** Os extratores não cronometram detecção, alinhamento, embedding, comparação nem busca.
- **Curva operacional da ISO/IEC 19795-6:2012 (§6.4.3.2): NÃO executada.** DET/ROC aqui vêm de reprocessamento offline de pares; em operação real a captura para no limiar e o comportamento do sujeito pode mudar.

## ✅ Como usar

1. **Prepare um CSV** com colunas `image_path`, `identity` e `demographic_group`. Exemplo (com rótulo auto-declarado):
   ```csv
   image_path,identity,demographic_group
   fotos/joao_1.jpg,joao,Branco
   fotos/joao_2.jpg,joao,Branco
   fotos/maria_1.jpg,maria,Pardo
   ...
   ```
   `audit_demographic.py` aceita `--demographic-columns "sexo,idade"` para interseccionalidade; as colunas extras aparecem no `_scores.csv`.
2. **Instale as dependências** (a partir da raiz do repo): `pip install -r tests/fairness_audit/requirements_fairness.txt`.
3. **Execute cada teste** (da raiz do repo):
   ```bash
   python tests/fairness_audit/audit_global.py --csv dados.csv --base-dir ./fotos --model auraface --seed 42
   python tests/fairness_audit/audit_demographic.py --csv dados.csv --base-dir ./fotos --model auraface --seed 42 --label-provenance auto_relato --threshold-policy unico_global
   python tests/fairness_audit/audit_thresholds.py --csv dados.csv --base-dir ./fotos --target-far 1e-4 --model auraface --seed 42
   # Para 1:N, forneça CSVs separados de galeria e queries
   python tests/fairness_audit/audit_1toN.py --gallery-csv galeria.csv --query-csv queries.csv --base-dir ./fotos --model auraface --multi-face-policy largest
   ```
   - `--model`: `auraface` (padrão) ou `arcface`.
   - `--seed`: semente da amostragem de pares e do bootstrap (reprodutível).
   - `--multi-face-policy` (todos os 4 scripts): `largest` (maior área XYXY, desempate por `det_score`), `confidence` (maior `det_score`, desempate por área), `skip` ou `error`. Padrão: `confidence` nos testes 1/2/3 e `largest` no 1:N. Política e contagens (`no_face`, `multi_face`, `skipped_multi_face`, `used`) ficam em `*_run_info.txt` e/ou `*_metrics.csv`.
   - `--label-provenance` (padrão `nao_informada`) e `--threshold-policy` (padrão `unico_global`): metadados obrigatórios de proveniência do rótulo e política de gestão de limiares (19795-10 §5.2.1 e §7.4.5).
   - `--n-bootstrap` (padrão 1000) e `--bootstrap-seed`/`--seed`: controlam os intervalos de confiança.
   - `--allow-unresolvable` em `audit_thresholds.py`: transforma o erro de alvo abaixo da resolução em aviso.

Os resultados são salvos sob `results/fairness_audit/` (`--output` controla o prefixo). Todos os relatórios registram o **device/provider efetivo**, não apenas o valor pedido em `--device`.

### Resultados reais de ArcFace e AuraFace em CPU/GPU (sem CSV)

`gen_real_audit.py` gera **resultados reais** das 4 combinações (`arcface`/`auraface` × `cpu`/`gpu`) a partir dos pares 1:1 já alinhados em `data/verification/*.bin`, sem download, e grava em cada pasta os 5 gráficos P0, CSVs de scores/métricas/ICs e `RESULTADOS_AUDITORIA_REAL.MD`:

```bash
python tests/fairness_audit/gen_real_audit.py --check-env   # diagnostico de interpretador/providers
python tests/fairness_audit/gen_real_audit.py               # 4 combinacoes (CPU + GPU)
# opções: --models, --devices, --benchmarks, --n-genuine-per-bench, --n-impostor-per-bench,
#         --seed, --bootstrap-seed, --n-bootstrap, --target-far, --batch-size, --output, --no-md, --check-env
```

Requer os pesos locais (`~/.insightface/models/buffalo_l/` e `Models/glintr100.onnx`) e, para `--devices gpu`, `onnxruntime` com `CUDAExecutionProvider` disponível. **Ambiente:** o `python` do PATH e `.venv` rodam só CPU; `.venv-gpu` tem `CUDAExecutionProvider` (DLLs CUDA/cublasLt carregadas via `ort.preload_dlls()`). Não é necessário ativar `.venv-gpu` manualmente: quando `--devices gpu` está ativo e o interpretador atual não tem CUDA, o script redireciona automaticamente para `.venv-gpu/Scripts/python.exe`; se a GPU não estiver efetiva, falha explicitamente em vez de rotular CPU como GPU. Para só CPU, use `--devices cpu`. **Escopo:** avaliação tecnológica de pares estáticos; não há *ground truth* demográfico local, então os "grupos" são as 5 condições de verificação dos benchmarks, nunca raça/sexo/idade inferidos da face (19795-10 §5.2.1). Ver `results/fairness_audit/RESULTADOS_AUDITORIA_REAL.MD` para números, gráficos e a análise de conformidade parcial.

## O que cada teste entrega

1. **`audit_global.py`** — EER, FAR/FRR no EER, AUC, IC 95% por bootstrap reamostrando sujeitos/identidades, `_scores.csv`, `_ci.csv`, `_det.png` (DET como manchete), `_roc.png` (contexto) e `_run_info.txt`.
2. **`audit_demographic.py`** — FMR **intra-grupo** (diagonal da matriz, usado nas medidas de equidade) separado de FMR **inter-grupo** (fora da diagonal, corrigindo a antiga regra RC9 que misturava os dois), FNMR intra-grupo, IC 95% (Wilson e bootstrap), FPD/FND (diferença e razão, **sem `inf`**), Gini, MXOG, média geométrica, deslocamento de scores (`mated`/`non-mated`), `_scores.csv`, `_ci.csv`, `_fmr_matrix.csv`, `_disparities.csv`, `_equitability.csv` (FMR intra-grupo), `_equitability_FNMR_intra.csv` (FNMR intra-grupo), `_score_shift.csv`, `_run_info.txt` e os 5 gráficos P0: `_det.png`, `_score_distributions.png`, `_forest_ci.png` (taxas e disparidades `_diff`/`_ratio` com IC 95%, em painéis separados por escala), `_confusion_heatmap.png`, `_threshold_curves.png`.
3. **`audit_thresholds.py`** — checa `check_target_far` **por grupo** (com `n_impostores_intra` de cada grupo) antes de calcular: se `target_far < ~3/n_impostores`, falha explicitamente (ou avisa com `--allow-unresolvable`) porque o alvo não é mensurável; reporta limiar, IC 95% do limiar e **FRR resultante**, e gera `_threshold_curves.png`.
4. **`audit_1toN.py`** — reporta **FPIR** (fração de probes not-in-gallery com ≥1 candidato acima do limiar) e **FNIR** (fração de probes in-gallery sem o candidato correto acima do limiar) com IC Wilson 95%, mantém `rank1_accuracy_T0_R1_closed_set` claramente rotulado como **T=0/R=1** (investigação, sem limiar) e amplia `_run_info.txt`.
5. **`gen_real_audit.py`** — gera os resultados reais das 4 combinações ArcFace/AuraFace × CPU/GPU sobre os `.bin` alinhados, com os 5 gráficos P0, CSVs/ICs e `RESULTADOS_AUDITORIA_REAL.MD` (detalhes na seção acima).

## Conceitos que precisam de explicação

- **IC 95% (intervalo de confiança):** faixa de valores plausíveis para a taxa verdadeira; dois números (limite inferior e superior) em vez de um único número. Aqui é calculado por **bootstrap** (reamostrar os dados muitas vezes com semente fixa) ou por Wilson para proporções. O bootstrap preserva as repetições dos sorteios **com reposição** e nunca usa scores isolados nem prefixos do nome do arquivo: para pares da **mesma pessoa** (`identity1 == identity2`), reamostra a pessoa e todos os seus pares juntos; para pares de **pessoas diferentes**, reamostra o par como unidade independente (somar os sorteios das duas pessoas deixaria o IC estreito demais). Nos resultados dos `.bin`, onde não há identidade de sujeito, `identity1 = identity2 = <benchmark>_p<pair_idx>` torna o bootstrap equivalente a reamostrar pares completos.
- **FMR intra-grupo vs inter-grupo:** FMR (*false match rate*, taxa de falsa aceitação de impostores) **intra-grupo** considera só pares de duas pessoas do mesmo grupo (diagonal da matriz `group1 × group2`); **inter-grupo** considera pessoas de grupos diferentes (fora da diagonal). Medidas de equidade da ISO/IEC 19795-10 / NIST IR 8429 usam o intra-grupo. Misturar os dois esconde ou inventa disparidades. No `audit_demographic.py`, **DET, distribuição de scores, deslocamento de scores e curva de limiar por grupo usam apenas impostores intra-grupo**, sem duplicar pares inter-grupo entre grupos; comparações inter-grupo ficam restritas ao `_fmr_matrix.csv` e ao heatmap, com cada par contado uma única vez.
- **Resolução ~3/n:** com `n` comparações impostoras e zero erros observados, o limite superior de 95% é aproximadamente `3/n`. Pedir `target_far = 1e-4` com 10.000 impostores não mede nada: o menor limite superior é ~3e-4. Para `1e-4` com IC útil são necessários ~3×10⁴ ou mais impostores independentes.
- **Proveniência do rótulo (19795-10 §5.2.1):** pertencimento a grupo deve ser **associado ao sujeito** (auto-relato ou registro oficial, §5.2.2.1), **não inferido diretamente da amostra biométrica**. Inferir raça ou gênero da face introduz correlações espúrias; declare sempre `--label-provenance`.
- **Política de limiar (§7.4.5):** declare se usa limiar único global ou limiares por grupo. Limiares distintos por demografia são *differential treatment* (§3.7), com implicações legais e éticas; não são um remédio automático para disparidade.
- **Gini e MXOG:** resumem equidade quando há mais de dois grupos; **menor é melhor**. MXOG é a maior taxa dividida pela média geométrica das taxas; Gini mede concentração entre 0 (igualdade) e 1 (concentração máxima). Taxa zero é tratada com `next_detectable`, nunca `inf`.
- **Differential performance não é discriminação:** uma diferença mensurável de score ou erro não prova intenção discriminatória nem causalidade. Qualidade de imagem, iluminação, pose, compressão e co-variáveis são confundidores documentados.

## Base legal / técnica

- **ISO/IEC 19795-6:2012** — diretrizes para **avaliação operacional** (Cláusula 6); não cobre testes de laboratório nem de vulnerabilidade. Estes scripts são avaliação tecnológica de pares estáticos, não um protocolo operacional.
- **ISO/IEC 19795-10:2024** — estimativa e reporte da variação de desempenho entre grupos (FTE, FTA, deslocamento de scores, taxas de erro, tempo de processamento e incerteza, Cláusulas 5 a 7). A norma não define quanto de diferencial é aceitável; isso cabe a reguladores e contratação.
- **Resolução CNDH nº 17/2025** (art. 4º §1º, §2º e art. 6º) — recomenda adotar as duas normas, testes validados por terceira parte e relatório público de impacto com avaliação sobre populações vulneráveis.

## O que NÃO afirmar

- **"Os scripts são conformes à ISO/IEC 19795-6:2012 ou 19795-10:2024."** Não afirmar: faltam plano operacional, ground truth independente, FTE/FTA, tempo de transação, incerteza completa e relatório padronizado.
- **"A taxa de erro operacional é FAR = x% / FRR = y%."** Em operação real sem ground truth independente, reporte **taxa de rejeição/aceitação do sistema**; FAR/FRR/FMR/FNMR só com verdade estabelecida por observação ou controle externo (19795-6 §5.2, §6.4.3.2).
- **"A curva ROC/DET descreve todos os limiares da operação."** Em teste operacional puro a captura para no limiar e o comportamento do sujeito pode mudar (§6.4.3.2); aqui a curva vem de reprocessamento offline de pares.
- **"FAR = 0 para o grupo G" ou "atingimos FAR ≤ 10⁻⁴"** sem `n_impostores` suficiente: zero erros implica apenas limite superior 95% ≈ `3/n`.
- **"Limiares diferentes por grupo resolvem o viés" ou "limiar único é inequitativo no Brasil".** A política de limiares deve ser declarada (§7.4.5); sem dados brasileiros representativos, nenhuma conclusão sobre o Brasil.
- **"Raça/etnia/gênero foram inferidos da face" ou "FairFace/RFW/BUPT são ground truth demográfico ISO".** §5.2.1 desaconselha inferir da amostra biométrica; rótulos percebidos ou de API são proveniência limitada, não auto-relato (§5.2.2.1).
- **"Há viés discriminatório / o algoritmo é racista"** a partir de differential performance: não há prova de intenção nem de causalidade.
- **"AUC/EER comprovam equivalência entre modelos ou grupos".** AUC integral pode inverter a ordem no regime de baixo FMR; use DET + erro a FAR fixo + ICs.
- **"Podemos usar FairFace/RFW/BUPT em produto ou vigilância policial".** Licenças CC BY 4.0 sem consentimento ou EULAs não-comerciais não autorizam uso comercial/policial; dados biométricos são sensíveis (LGPD).

## Datasets, licenças, consentimento e alerta Brasil

| Dataset | Licença / consentimento | Uso adequado | Alerta para o Brasil |
|---|---|---|---|
| **UFPR-PEs** | Uso acadêmico não-comercial mediante acordo | **Caminho defensável para o Brasil**: rótulos **auto-declarados** segundo categorias **IBGE** (branco, preto, pardo, amarelo, indígena), vídeo público 360p–720p | Políticos eleitos (não amostra representativa); compressão e qualidade confundem com demografia; exige controle de dificuldade |
| **Casual Conversations v1/v2** | Acordo limitado; participantes pagos e consentidos; v2 inclui Brasil | Referência de consentimento e auto-relato | Vídeos controlados (~1 min), não captura operacional; licença restrita |
| **FairFace** | CC BY 4.0; sem consentimento; raça **percebida por anotadores** | Análise exploratória acadêmica | Não é dataset de identidade; esquema de 7 raças **não inclui `parda`** nem IBGE |
| **RFW** | EULA institucional não-comercial, sem redistribuição; herda MS-Celeb-1M | Verificação 1:1 balanceada | 4 categorias não mapeiam para branco/preto/pardo/amarelo/indígena; uso policial/comercial vedado |
| **BUPT-Balancedface** | Não-comercial mediante solicitação; sem consentimento | Treino/estudo de balanceamento em pesquisa | Celebridades ocidentais, não representativo do Brasil; MS-Celeb-1M descontinuado por consentimento |

**Síntese:** FairFace + RFW + BUPT-Balancedface **não sustentam afirmação sobre a população brasileira** (taxonomia sem `parda`, rótulos percebidos/sem consentimento, domínio Global North). Para afirmação Brasil-específica, use UFPR-PEs com acordo e controle de dificuldade/qualidade, ou coleta própria consentida com rótulos auto-declarados, mais validação por terceira parte (CNDH 17/2025, art. 4º §2º).

## GPU (opcional)

Para rodar com GPU, use a venv separada `.venv-gpu` e `requirements-gpu.txt` (`onnxruntime-gpu[cuda,cudnn]==1.32.0`, [PyPI](https://pypi.org/project/onnxruntime-gpu/1.32.0/)). Instale com `PIP_NO_DEPS=1`: sem isso o `insightface` puxa o `onnxruntime` CPU e sobrescreve o módulo GPU ([instalação oficial](https://onnxruntime.ai/docs/install/)).

```powershell
python -m venv .venv-gpu
$env:PIP_NO_DEPS='1'
.\.venv-gpu\Scripts\python -m pip install --no-cache-dir -r requirements-gpu.txt
```

`onnxruntime-gpu` 1.32.0 é build CUDA 13.0 / cuDNN 9 e exige driver 13.0 ou superior. O extras `[cuda,cudnn]` traz as DLLs via pip; para CUDA 12.x use build separado, com 12.8 ou superior.

Os quatro scripts aceitam `--model arcface` ou `--model auraface` e `--device cpu`, `cuda` ou `auto`. Exemplo:

```bash
.venv-gpu\Scripts\python.exe tests/fairness_audit/audit_global.py --csv dados.csv --model auraface --device cuda
.venv-gpu\Scripts\python.exe tests/fairness_audit/audit_1toN.py --gallery-csv galeria.csv --query-csv queries.csv --model arcface --device auto
```

Confira o **provider efetivo** no `*_run_info.txt` (por exemplo, `CUDAExecutionProvider`); um pedido de CUDA pode cair para CPU se o provider não existir. `torch` em `requirements-gpu.txt` é opcional e serve só ao fine-tuning, não à inferência das auditorias.

**RC13 resolvido:** `download_auraFace_weights.sh` passou a ter bit executável no índice do Git (`100755`, via `git update-index --chmod=+x`, com autorização do usuário). No Linux/macOS: `./download_auraFace_weights.sh` ou `bash download_auraFace_weights.sh`.

## Estrutura esperada do CSV

`image_path,identity,demographic_group` (caminho relativo a `--base-dir` ou absoluto). Para 1:N: um CSV de galeria e outro de queries (mesmas colunas). Colunas extras opcionais podem ser passadas via `--demographic-columns`.
