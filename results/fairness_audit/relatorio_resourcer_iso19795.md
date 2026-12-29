# Relatório crítico: ISO/IEC 19795-6:2012, ISO/IEC 19795-10:2024, visualização honesta e critérios de aceitação para `tests/fairness_audit/`

**Escopo:** análise documental e de código, sem edição de arquivos do repo, sem escrita em Git e sem postagem no GitHub. Contexto normativo brasileiro: [Resolução CNDH nº 17/2025](https://www.gov.br/participamaisbrasil/resolucao-dispoe-sobre-uso-de-tecnologias-de-reconhecimento-facial-em-espacos-publicos-dos-estados-e-df) (art. 4º §1º sugere adotar ISO/IEC 19795-6:2012 e ISO/IEC 19795-10:2024 para demonstração científica de eficácia; §2º recomenda testes conduzidos/validados por terceira parte; art. 6º exige relatório público de impacto algorítmico com avaliação específica sobre populações vulneráveis) e a [Cartilha CNDH](https://www.gov.br/mdh/pt-br/assuntos/noticias/2026/dezembro/cndh-empossa-conselheiros-para-o-bienio-202620132028-em-reuniao-que-marca-os-78-anos-da-declaracao-universal-dos-direitos-humanos/cndh-cartilha-reconhecimento-facial.pdf).

**Grau de certeza das fontes (declaração obrigatória de limites):**
- **[A] Texto normativo oficial lido diretamente:** [preview oficial iTeh 19795-6:2012](https://cdn.standards.iteh.ai/samples/50873/6e8f0c90c65145418d3c11cb7bda2be6/ISO-IEC-19795-6-2012.pdf) (até 6.2.1) e [preview oficial iTeh 19795-10:2024](https://cdn.standards.iteh.ai/samples/81223/8931fe971d6c4fd19d620f20c1fcac10/ISO-IEC-19795-10-2024.pdf) (até 5.2.2.1), além dos índices/escopos oficiais em [iso.org/standard/50873](https://www.iso.org/standard/50873.html) e [iso.org/standard/81223](https://www.iso.org/standard/81223.html).
- **[B] Adoção nacional integral (texto completo equivalente):** [ГОСТ Р ИСО/МЭК 19795-6-2015](https://files.stroyinf.ru/Data/604/60490.pdf) — permitiu ler a Cláusula 6 completa e os Anexos A–G da 19795-6:2012.
- **[C] Sumário de alto nível (não texto normativo integral):** para 19795-10:2024 Cláusulas 6–7, o texto disponível é o **índice oficial (TOC)** + convergência com [NIST IR 8429](https://pages.nist.gov/frvt/reports/demographics/nistir_8429.pdf), [FRTE 1:N](https://pages.nist.gov/frvt/html/frvt1N.html) e literatura secundária. Não baixei nem redistribuí o PDF integral de fonte não autorizada encontrado na web. Onde o detalhe numérico exato da cláusula não foi verificado no texto oficial, isso está marcado explicitamente.

---

## 1. ISO/IEC 19795-6:2012 — o que exige uma avaliação operacional e o que os 4 scripts cobrem

**Fato normativo central [A]:** o *Scope* diz que a Parte 6 fornece diretrizes para **testes operacionais**, especifica métricas de desempenho de sistemas operacionais, detalha dados que podem ser retidos para monitoramento e especifica requisitos de método, registro e relato; **não cobre testes de laboratório nem testes de vulnerabilidade**. **Conformidade [A]:** "An operational evaluation is in conformance with this part of ISO/IEC 19795 if it is planned, executed and reported in accordance with the requirements of Clause 6."

**Distinção metodológica decisiva [A, §5.2; B, §6.4.3.2]:**
- Em teste tecnológico/cenário, o *ground truth* é conhecido → medem-se FMR/FNMR (FAR/FRR) e FPIR/FNIR.
- Em operação real, o *ground truth* **geralmente é desconhecido** → medem-se **taxas de aceitação e rejeição do sistema**; para converter em FAR/FRR são necessárias observações ou controles adicionais que estabeleçam a legitimidade da identidade claimada.
- A nota do §6.4.3.2 [B] acrescenta que **uma curva de compromisso de erro (curva de operação em limiares não usados na operação) não é obtível em teste operacional puro**, porque (1) a captura pode parar ao atingir o limiar operacional e (2) os sujeitos podem modificar comportamento conforme os limiares.

Portanto: `audit_global.py` (ROC/AUC/EER/FAR/FRR a partir de pares *offline*), `audit_demographic.py`, `audit_thresholds.py` e `audit_1toN.py` são **avaliações tecnológicas/cenário de pares e galerias estáticas**, não avaliação operacional nos termos da 19795-6. O README de `tests/fairness_audit/README.MD` já declara isso com honestidade (linha 35: "usam seus conceitos de métrica e reporte, não um protocolo operacional completo"). **Não se deve reivindicar conformidade com a 19795-6:2012.**

### Elementos da Cláusula 6 [A/B] × scripts atuais

| Elemento normativo (19795-6:2012) | Já coberto em `tests/fairness_audit/` | Lacuna | Prioridade TCC |
|---|---|---|---|
| **6.1.1–6.1.5** Objetivo/escopo; critérios de inclusão do sistema; especificação do sistema (hardware/software/versão/config); funcionalidades biométricas; medidas de desempenho | Parcial: `--model`, `device` efetivo (provider ONNX), `multi_face_policy` e contagens em `*_metrics.csv` / `*_run_info.txt` (`common.py:40-64`, `audit_global.py:83-101`) | Ausente: especificação completa da cadeia detection→alignment→embedding→comparator→decisão; versões de pesos/modelos; justificativa de inclusão do sistema; definição explícita das medidas operacionais | **Alta** |
| **6.2.1–6.2.9** Características da aplicação: conceito de operação, orientação ao usuário, níveis de esforço e política de decisão, sistemas multi-instância, ambiente, fatores de implantação, aclimatação, habituação/habilidade | Parcial: política multi-face explícita e registrada (`largest`/`confidence`/`skip`/`error`) | Ausente: conceito de operação (câmera, distância, iluminação, fluxo, operador), instruções ao usuário, política de esforço/decisão, múltiplas instâncias, aclimatação/habituação, efeito de operadores | **Alta** (moldura do TCC) |
| **6.3.1–6.3.5** Plano de teste: implementação/configuração; população de teste; transações "genuíno" e "impostor" com **ground truth independente do sistema**; registro de dados; critérios de exclusão; volume de transações e precisão estatística (Anexo D) | Parcial: CSV `image_path,identity,demographic_group`, geração reprodutível de pares com `--seed` (`data_loader.py:26-111`), RC9 de atribuição de grupos, filtro de pares válidos após extração | Ausente: plano de teste formal; verificação independente de identidade; protocolo de "impostor" em operação (§6.3.4.4); critérios de exclusão pré-declarados; cálculo de tamanho amostral (Anexo D: `n > (z_α+z_β)²[2p(1-p)/δ²]`, exemplo `n=363` por scanner) | **Alta** |
| **6.4.1** Throughput (medição de tempo de transação; registered vs unregistered separadamente) | Nenhum script mede tempo; `extract_embeddings` não cronometra | Ausente: mediana/média/desvio-padrão de duração de transação, método de medição (manual vs automático), separação registered/unregistered | **Alta** |
| **6.4.2** Análise de registro (FTE — *failure-to-enrol*), nº de sujeitos/transações, fração de pré-registrados | Indireto e insuficiente: `extract_stats["no_face"]` (`common.py:94-113`) é falha de **detecção/extração em imagem de teste**, não FTE de enrolamento | Ausente: FTE, nº de tentativas de enrolamento, pré-registro, registro de exceções | **Alta** |
| **6.4.3.1** Análise de reconhecimento: taxa de rejeição do sistema (verificação) / taxa de identificação (1:N) + nº de sujeitos, transações e enrolados | Parcial: produtos derivados de scores (EER, FAR/FRR, rank-1 closed-set, true reject open-set, false accept em `audit_1toN.py:145-163`) | Ausente: **taxa de rejeição/aceitação do sistema** no limiar operacional sem *ground truth*; tamanho da galeria e nº de enrolados no 1:N | **Média-Alta** |
| **6.4.3.2** FAR/FRR, FPIR/FNIR **somente quando há ground truth**, com indicação de como as transações de verdade foram obtidas, distribuição de tempo entre captura e comparação, e **significância estatística** | FAR/FRR/EER calculados (`metrics.py:11-42`); `audit_1toN.py` separa closed/open-set (RC11) | Ausente: significância estatística / intervalos de confiança (**`bootstrap_ci` existe em `metrics.py:45-54` mas não é chamado por nenhum dos 4 scripts**); tempo entre captura e comparação; FPIR/FNIR nominais no 1:N | **Máxima** |
| **6.5.1–6.5.4** Relatório: objetivos, descrição da aplicação, cópia do plano, **desvios e volumes excluídos com justificativa**, resultados, significância, itens não aplicáveis/indisponíveis declarados com motivo, **análises adicionais separadas**, observações separadas, estrutura do Anexo G | Parcial: `*_run_info.txt` registra modelo, device, política e contagens; `README.MD:24` declara limitações | Ausente: relatório no formato Anexo G; tabela de desvios/exclusões; distinção formal entre teste principal e análise adicional; explicitação de "não aplicável / informação indisponível" | **Alta** |
| **6.6** Manutenção de registros (fotos da layout operacional, contatos com fornecedores, formulários/tabelas de coleta; justificar não retenção) | Parcial: logs de execução em TXT/CSV | Ausente: evidência de configuração do ambiente físico, formulários, política de retenção/justificativa | **Média** |

**Veredito 19795-6:** os scripts implementam **um subconjunto de métricas de avaliação tecnológica de 1:1 e 1:N** compatível com o "espírito" de reporte da norma, mas **nenhum dos elementos operacionais exigidos pela Cláusula 6 está completo**. Afirmar "conforme à ISO/IEC 19795-6:2012" seria uma afirmação falsa.

---

## 2. ISO/IEC 19795-10:2024 — quantidades exatas de variação demográfica e lacunas

**Escopo [A]:** "performance refers to **failure-to-enrol rate, failure-to-acquire rate, shifts in comparison score, recognition error rates, and aspects of response and processing time (throughput)**"; aplicável a **technology, scenario e operational evaluations**. **Conformidade [A]:** Cláusulas **5 a 7**.

**Definições normativas verificadas [A, Cláusula 3]:** DPM (3.1, *differential performance measure*); **FND** (3.2, diferença de taxas de erro falso-negativo, expressável como diferença matemática *ou* razão); **FPD** (3.3, o mesmo para falso-positivo); *comparison score differential measure* (3.4), *mated* (3.5) e *non-mated* (3.6); *differential treatment* (3.7); variáveis categóricas (3.8), contínuas (3.9) e **interseccionais** (3.10); *demographic reference database* (3.12); **AEM** — *aggregate equitability measure* (3.13); **IC** (3.14, "Unless otherwise stated, the threshold for statistical significance, α, is 0.05, which equates to a 95 % probability"); *effect magnitude* (3.15).

**Planejamento [A, 5.1]:** exige plano **antes** da execução com: objetivos/hipóteses; variáveis e grupos demográficos; medidas de desempenho; DPMs e/ou medidas de deslocamento de score; **magnitudes de efeito de interesse**; como as variáveis demográficas serão medidas/coletadas; fatores manipulados/fixados/bloqueados e contrabalanço; controles de fatores não testados; **tamanho amostral-alvo com justificativa de seleção de coortes e erros tipo I e II**; incerteza esperada; testes estatísticos; equilíbrio entre validade interna e externa; **desvios em relação às condições operacionais devem ser registrados e reportados**. A norma **não define quanto de diferencial é aceitável** — isso cabe a reguladores ou diretrizes de contratação (5.1, 7.4.3).

**Ground truth demográfico [A, 5.2.1–5.2.2.1]:** pertencimento a grupo **deve ser associado ao sujeito, não inferido diretamente da amostra biométrica** ("should not be inferred directly from biometric samples... Estimating demographic groups from biometric samples can introduce spurious correlations"); deve ser coletado junto com a amostra; quando sexo é incluído, **deve ser determinado por DNA ou auto-relato** e a forma deve ser documentada em 7.3.

**Execução e cálculo [TOC oficial + NIST IR 8429 / FRTE 1:N — certeza C]:**
- 6.1/6.2 geração de ensaios *mated* e *non-mated* (1:1 e 1:N); 6.3 seleção de limiar;
- **6.4** DPM para **dois grupos**: diferença matemática (6.4.2) e razão (6.4.3) — FPD/FND (nota [A, 3.2/3.3]: 10 pp ou fator 2);
- **6.5** para **mais de dois grupos**: maior taxa de erro **relativa à média geométrica** (6.5.2; NIST FRTE 1:N denomina MXOG = máximo de 8 FPIRs / média geométrica e afirma que Gini e MXOG são "required by ISO/IEC 19795-10:2024") e **coeficiente de Gini** (6.5.3, [0,1], menor melhor);
- **6.6** diferenciais em identification trials (FPIR/FNIR);
- **6.7** diferenciais de **FTE, FTA e duração da transação**; **6.8** variáveis contínuas;
- **6.9** *comparison score differential measures* (estatísticas de distribuições *mated*/*non-mated* por grupo);
- **6.10** incerteza: 6.10.1 em DPMs, 6.10.2 amostragem da população-alvo, 6.10.3 requisitos de tamanho amostral.
- **Cláusula 7:** 7.1 desenho experimental; 7.2 aplicação-alvo; 7.3 população de teste (inclui como sexo foi determinado); 7.4.1 dados coletados anteriormente; 7.4.2 dois ou mais grupos; 7.4.3 benchmark; 7.4.4 métricas de trade-off de erro; **7.4.5 política de gestão de limiares**; 7.5 relato de deslocamento de scores; 7.6 tratamento de exceções. Anexos A (exemplo de tamanho amostral) e B (AEM).

### Quantidades da 19795-10 × scripts atuais

| Grandeza exigida (19795-10) | Já coberto | Lacuna concreta no código | Prioridade |
|---|---|---|---|
| **FAR/FRR (FMR/FNMR) por grupo** (3.2, 3.3, 6.4) | `audit_demographic.py:72-98` calcula FAR, FRR, EER por grupo em **um limiar** (padrão: EER global) | Limiar único derivado do próprio conjunto; sem ICs; sem FPD/FND padronizados; sem política de limiar declarada; RC9 mistura impostores **intra e inter-grupo** no FAR de cada grupo, enquanto [NIST IR 8429 §2](https://pages.nist.gov/frvt/reports/demographics/nistir_8429.pdf) define `FMR_i` **apenas entre pares do mesmo grupo** e explicitamente exclui FMR inter-grupo dos cálculos de equidade | **Máxima** |
| **Diferença e razão FPD/FND** (6.4.2/6.4.3) | `metrics.py:57-75` (`fairness_disparity`: `difference`, `ratio` max/min); impresso em `audit_demographic.py:96-107` | `ratio = inf` quando `min=0` (`metrics.py:74`); nenhuma proteção para taxa zero estimada com amostra finita; **sem IC para a razão/diferença** | **Máxima** |
| **>2 grupos: maior erro / média geométrica (MXOG) e Gini** (6.5.2/6.5.3) | Nada | Ausentes Gini, MXOG, AEM (Anexo B), e índice combinado FPD+FND | **Alta** |
| **FTE / FTA** (1 Scope, 6.7) | Nada | `extract_stats["no_face"]` e `skipped_multi_face` são contagens de falha de detecção em imagens já coletadas — **não são FTE (falha de enrolamento) nem FTA (falha de aquisição em transação)**; não há distinção sujeito vs transação nem denominação | **Máxima** |
| **Tempo de resposta/processamento (throughput)** (1 Scope, 6.7) | Nada | Nenhuma medição com `time.perf_counter()`; nenhuma separação detecção vs embedding vs comparação vs busca; nenhum registro de hardware/carga (NIST FRTE 1:N usa `std::chrono::high_resolution_clock` em servidor sem carga) | **Alta** |
| **Deslocamento de comparison score (mated/non-mated)** (3.4–3.6, 6.9, 7.5) | Nada exportado | Scores de similaridade são calculados em memória e **descartados**: não há CSV de scores por par com `group1`/`group2`/`label`, nem médiana/IQR/quantis por grupo, nem teste de deslocamento (ex. Mann–Whitney/KS com IC) | **Máxima** |
| **Incerteza estatística: IC 95% de cada métrica e de cada disparidade** (3.14, 6.10, 5.1) | **`bootstrap_ci` implementado em `metrics.py:45-54`, porém NÃO invocado em nenhum script** | FAR, FRR, EER, AUC, rank-1, thresholds e disparidades são todos reportados como pontos sem intervalo; ausente potência/erro tipo I–II e tamanho amostral | **Máxima** |
| **Identification (FPIR/FNIR) e política de limiar único** (6.6, 7.4.5) | `audit_1toN.py` reporta `rank1_accuracy_closed_set` (top_k=1 com `threshold=0.45`), `true_reject_rate_open_set`, `false_accept_rate` | Não reporta **FPIR** (fração de buscas não-mated com ≥1 candidato acima do limiar) nem **FNIR** (buscas mated sem o par correto acima do limiar) na definição NIST/ISO; `rank1` com limiar T>0 ≠ investigação T=0, R=1; ausentes Gini/MXOG de FPIR e efeito do tamanho da galeria | **Alta** |
| **Limiares por grupo para FAR alvo** (6.3, 7.4.5) | `audit_thresholds.py` calcula threshold empírico por grupo (`--target-far`, padrão `1e-4`) | Resolução estatística: `impostor_per_identity=5` → `n_imp = 5·N_identidades`; com `n_imp = 10.000`, `floor(1e-4·n)=1`, o limiar é simplesmente o **maior score impostor**, e FAR ≤ 1e-4 não é estimável (limite superior ~3/n ≈ 3e-4); sem IC do limiar, sem avaliação do FRR resultante, sem política de limiar único vs por grupo | **Máxima** |
| **Relato padronizado** (Cláusula 7: 7.1–7.6) | `*_metrics.csv`, `*_disparities.txt`, `*_run_info.txt` + README com ressalvas | Ausente: plano pré-registrado, descrição da aplicação-alvo, população de teste com origem/consentimento e forma de determinação de sexo/raça, benchmark de referência, política de tratamento de exceções (no_face/multi_face), tabela de desvios, AEM, relatório público no espírito do art. 6º da Resolução CNDH 17/2025 | **Alta** |
| **Variáveis interseccionais e ground truth demográfico independente** (3.10, 5.2.1, 5.2.2) | CSV aceita uma coluna `demographic_group` (string livre; RC9 usa `group1`/`group2`) | Sem suporte a múltiplas colunas (`sexo`, `racacor`, `idade`, `interseccional`), sem metadados de origem do rótulo (auto-relato vs anotador vs classificador), sem alerta normativo contra inferir demografia da própria face | **Alta** |

**Veredito 19795-10:** há uma **base de cálculo de pontos** (FAR/FRR/EER por grupo, max/min, thresholds por grupo, separação closed/open-set), mas **nenhuma das quantidades centrais que definem a norma está completa**: FTE/FTA, tempo, deslocamento de score, MXOG/Gini/AEM, incerteza (com `bootstrap_ci` parado), plano estatístico e relatório padronizado. Conformidade à 19795-10:2024 **não pode ser afirmada**.

---

## 3. Visualizações cientificamente adequadas e honestas

Referências técnicas: [Martin et al. 1997 (DET)](https://www.isca-archive.org/eurospeech_1997/martin97b_eurospeech.pdf), [NIST *Performance Measures for Binary Detectors: A Practitioner's Field Guide*](https://ai-challenges.nist.gov/uassets/metrics.pdf) (§2.1–2.2, §5.5–5.6, §6.5), [NIST IR 8280 Anexo 15](https://pages.nist.gov/frvt/reports/demographics/annexes/annex_15.pdf), [NIST IR 8429](https://pages.nist.gov/frvt/reports/demographics/nistir_8429.pdf), [Ahmed & Imtiaz, *Beyond ROC-AUC* (arXiv:2606.20680)](https://arxiv.org/abs/2606.20680).

**Por que DET, não ROC, como gráfico principal:** o ROC (FPR × TPR) comprime a região de baixas taxas no canto superior-esquerdo; o DET plota **FNR × FAR** em escala probit (`Φ⁻¹(FNR)` vs `Φ⁻¹(FAR)`), preservando resolução em `FAR = 10⁻² … 10⁻⁴`, e o ponto EER cai na diagonal de identidade. Não é necessário assumir scores gaussianos para usar DET; a linearidade é apenas consequência do modelo gaussiano. Limites: `Φ⁻¹(0) = -∞` e `Φ⁻¹(1) = +∞` → **taxas 0 ou 1 exigem clipping/regla explícita e devem ser anotadas**, nunca silenciosamente omitidas. O guia do NIST e o artigo de 2026 mostram que **ROC-AUC integral pode inverter a ordem de dois sistemas** (FaceNet vs ArcFace: AUC maior para FaceNet, mas TMR maior a `FMR=10⁻³` para ArcFace, com ICs bootstrap não sobrepostos). Recomendação: **DET + FNMR a FAR fixo + IC 95% como manchete; ROC/AUC/EER apenas como contexto suplementar.** Manter o ROC já gerado em `audit_global.py` é legítimo, mas insuficiente como manchete.

| Visualização | Conteúdo honesto / objetivo | Prioridade TCC | Ressalvas obrigatórias na legenda |
|---|---|---|---|
| **1. DET por grupo (escala probit ou log)** | FNR × FAR para cada grupo + curva global, com **marcador no limiar operacional único** e faixa/bandas de IC 95% (bootstrap estratificado por sujeito) | **P0** | Rotular eixos em probabilidades (0,1%; 1%; 5%…), declarar regra de clipping para 0/1, nº de pares *mated*/*non-mated* por grupo, e que é avaliação **tecnológica**, não curva operacional 19795-6 §6.4.3.2 |
| **2. Histograma / densidade de scores (`mated` e `non-mated`) por grupo + linha do limiar** | Mostra **deslocamento global de distribuições**, não só caudas; exigência implícita de 3.4–3.6/6.9/7.5; NIST IR 8280 Anexo 15 usa boxplot + **violin** justamente por distribuições bimodais | **P0** | Eixo do score e unidade (similaridade cosseno); anotar mediana/IQR e deslocamento com IC; nunca normalizar/esconder caudas; exportar scores em CSV |
| **3. Forest plot / errorbar de IC 95% para FAR, FRR, EER e disparidades (diferença e razão)** | Substitui os barplots sem erro de `audit_demographic.py:109-116`; uma linha por grupo/razão, com limite do limiar e `n` anotado | **P0** | Usar `bootstrap_ci` (ou Wilson/Clopper–Pearson para proporções); **IC de razão pode ser assimétrico** e não pode incluir ∞ sem tratamento; razão com denominador 0 → reportar "não estimável" + limite superior, nunca `inf` |
| **4. Heatmap de confusão inter-grupos (FMR_ij / FAR por `group1 × group2`)** | Separa **FMR intra-grupo** (`i=j`, usado na equitable measure conforme NIST IR 8429 §2) de **FMR inter-grupo** (`i≠j`); corrige a mistura da RC9 | **P0** | Anotar `n_imp` por célula; escala log10 para FMR; marcar células com `0 observado` e mostrar limite superior (3/n) |
| **5. Curva do limiar: FAR e FRR (ou FNMR a FAR alvo) vs threshold, com linha do alvo e banda de incerteza** | Torna visível a resolução do `audit_thresholds.py`: onde o alvo `1e-4` é ou não estimável; mostra o custo de FRR do limiar único vs por grupo | **P0** | Declarar `n_impostores` e a menor taxa mensurável ≈ `1/n` (ou limite superior 95% ≈ `3/n`); não plotar "FAR=0" como sucesso |
| **6. Raincloud / violin + boxplot de scores por grupo (ou distribuição de FTE/FTA e tempo por grupo)** | Combinar densidade + caixa + pontos (ou enxame amostrado) evita esconder bimodalidade e outliers; NIST Anexo 15 usa violin para esse fim | **P1** | Com `n` grande, amostrar pontos e declarar; eixo de tempo em ms/s com mediana + IQR + P95 |
| **7. FTE/FTA e tempo de processamento por grupo (barras com IC + n de tentativas)** | Dá visibilidade às grandezas 1 Scope / 6.7 da 19795-10 e ao throughput 6.4.1 da 19795-6 | **P1** | Denominador explícito (sujeitos ou transações); separar detecção / embedding / comparação / busca; declarar hardware, provider efetivo e carga |
| **8. Gini / MXOG / AEM com IC bootstrap (evolução ou comparativo modelo A vs B)** | Resumo de equidade >2 grupos (6.5.2/6.5.3, Anexo B); NIST FRTE 1:N reporta Gini e MXOG | **P1** | Menor é melhor; declarar número de grupos e o `ε`/tratamento de taxa zero (NIST IR 8429 §2.3 recomenda substituir por menor valor estatisticamente sustentável, não `ε` arbitrário) |

**Caveats de eixo, escala, DPI e amostra (valem para todos os gráficos):**
- **DPI ≥ 200–300** (`plt.savefig(..., dpi=300, bbox_inches="tight")`), fontes legíveis, legenda fora da área de dados, titular com modelo/device/política/limiar/`seed`.
- **Log/probit:** nunca usar `log10(0)`; aplicar clipping declarado ou plotar marcador de limite superior; rotular ticks em probabilidade, não em quantil.
- **`n` sempre visível:** `n_genuine`, `n_impostor`, `n_sujeitos`, `n_identidades`, tamanho da galeria, e contagens `no_face/multi_face/skipped/used`; **FAR = 0 não significa FAR nula** — com `n` comparações, o limite superior 95% é ≈ `3/n` (regra do três).
- **Resolução mínima para FAR alvo:** para `FAR ≤ 1e-4` com IC útil, são necessários ~`3×10⁴` ou mais impostores independentes; para `1e-6`, ~`3×10⁶` (NIST IR 8280 usou **108.000.690** comparações impostoras para fixar o limiar de `FMR = 1e-4`). Com o `audit_thresholds.py` atual (`5` impostores/identidade), seria preciso ≥ 6.000 identidades só para atingir a ordem de `1e-4`.
- **Independência:** bootstrap deve reamostrar **sujeitos/identidades** (ou pares agrupados por sujeito), não pares independentes, porque vários pares compartilham a mesma imagem/sujeito; NIST guia recomenda bootstrap estratificado para bandas de curva.
- **Sem inferência causal:** score shift, pose, iluminação, compressão, qualidade de captura e co-variáveis são confundidores documentados na revisão de [Kotwal & Marcel (arXiv:2502.02309)](https://arxiv.org/abs/2502.02309) e em [UFPR-PEs (arXiv:2608.30688)](https://arxiv.org/abs/2608.30688).

---

## 4. Critérios de aceitação (objetivos, verificáveis, sem download)

**Regra de ouro:** suíte `pytest` permanente **100% offline**, usando apenas dados sintéticos em memória; **zero download de datasets ou pesos**; nenhum teste depende de `.venv-gpu`, `buffalo_l`, AuraFace ou arquivo externo. Os 9 testes atuais em `tests/test_fairness_audit_common.py` já seguem esse padrão (bbox XYXY, `largest`/`confidence`, provider efetivo, `extract_embeddings` com stub, `compute_eer` com scores constantes) — preservar e estender.

| # | Critério de aceitação | Teste permanente (dado sintético) | Artefato exigido na execução real |
|---|---|---|---|
| A1 | Nenhuma dependência de rede/dataset/pesos na suíte; `pytest -q tests/` passa com `onnxruntime` CPU e sem GPU | `test_no_network_or_weights_in_pytest` (mock/ausência de chamada a `get_embedder` nos testes unitários; monkeypatch falha se tentar download) | — |
| A2 | `bootstrap_ci` **usado** e estatisticamente correto (`alpha=0.05`, seed fixa, reprodutível, reamostragem por sujeito) | `test_bootstrap_ci_covers_known_proportion`, `test_bootstrap_ci_seed_reproducible`, `test_bootstrap_resamples_by_subject` | `*_ci.csv` com `metric, group, point, ci_low, ci_high, n, seed` |
| A3 | FMR/FNMR por grupo **intra-grupo** separados de **inter-grupo** (correção RC9) | `test_pair_group_mask_separates_within_and_cross_impostors`, `test_fmr_matrix_diagonal_vs_offdiagonal` | `*_fmr_matrix.csv` (`group1,group2,n_imp,fmr,fmr_ci_low,fmr_ci_high`) + `*_confusion_heatmap.png` |
| A4 | Razão e diferença com tratamento de taxa zero (sem `inf`) + IC 95% da razão | `test_fairness_disparity_zero_denominator_not_inf`, `test_disparity_ci_bootstrap` | `*_disparities.csv` (`fp_diff, fp_ratio, fn_diff, fn_ratio` + ICs) e `*_disparities.txt` |
| A5 | Métricas de >2 grupos implementadas: Gini, MXOG, AEM (com tratamento de zeros) | `test_gini_perfect_equality_and_concentration`, `test_mxog_geometric_mean`, `test_aem_bounds` | `*_equitability.csv` |
| A6 | FTE, FTA e tempo de processamento por grupo, com denominadores e política de exceção | `test_fte_fta_denominators_and_exception_policy`, `test_timing_summary_median_iqr_p95` | `*_operations.csv` (`group,attempts,fte,fta,median_ms,iqr_ms,p95_ms`) + `*_operations.png` |
| A7 | Exportação de scores por par e gráficos obrigatórios (DET, score density/violin, forest IC, threshold-vs-FAR/FRR) | `test_plot_generation_with_synthetic_scores` (usa `Agg`, sem GUI, verifica existência/não-vazio dos PNGs e colunas do CSV de scores) | `*_scores.csv`, `*_det.png`, `*_score_distributions.png`, `*_forest_ci.png`, `*_threshold_curves.png` |
| A8 | Aviso de resolução estatística quando `target_far < ~3/n_imp` (falha explícita em vez de limiar enganoso) | `test_target_far_below_resolution_raises_or_warns` | `*_run_info.txt` com `n_impostores`, `min_resolvable_far`, `upper_95_bound_at_zero` |
| A9 | Metadados de rótulo demográfico e política de limiar declarados (5.2.1, 7.4.5) | `test_demographic_metadata_provenance_required`, `test_threshold_policy_recorded` | `*_run_info.txt` com `label_provenance`, `threshold_policy`, `device`, `multi_face_policy`, `extract_stats`, `seed`, `versions` |
| A10 | README documenta: escopo tecnológico (não operacional), **não conformidade**, limitações de amostra/resolução, licenças/consentimento, e "o que NÃO afirmar" | — (revisão documental) | `tests/fairness_audit/README.MD` atualizado |

**Formato mínimo obrigatório por execução:** `*_metrics.csv` + `*_scores.csv` + `*_ci.csv` + `*_run_info.txt` (incluindo `model`, `device` efetivo, `multi_face_policy`, `extract_stats`, `seed`, `label_provenance`, `threshold_policy`, `n`, `min_resolvable_far`) + PNGs de DET, distribuição de scores, forest IC e curva de limiar. Sem um desses artefatos, o resultado não deve ser usado como evidência no relatório de impacto.

---

## 5. Datasets públicos: licenças, consentimento e alertas para o contexto brasileiro

A 19795-10 §5.2.1 exige *ground truth* demográfico associado ao sujeito e não inferido da imagem. Isso **desqualifica rótulos percebidos automáticos como "ground truth"** e torna obrigatório declarar a proveniência do rótulo. Catálogo independente de licenças/consentimento: [3FA *Datasets and Models*](https://www.3fa.ca/learn/datasets-and-models) e [Face Datasets and Consent](https://face-benchmark.org/face-recognition/datasets-and-consent).

| Dataset | Licença / acesso / consentimento | Uso adequado | principais vieses e alertas brasileiros |
|---|---|---|---|
| **[FairFace](https://github.com/joojs/fairface)** ([paper](https://arxiv.org/abs/1908.04913)) | **CC BY 4.0** explícita no repositório; 108.501 imagens de YFCC-100M/Flickr; **sem consentimento dos retratados**, rótulos de raça são **percebidos por anotadores** | Balanceamento demográfico para análise exploratória de atributos/score shift em regime acadêmico, com atribuição | **Não é dataset de identidade** (não fornece pares genuínos multi-imagem por pessoa; o CSV do repo atual exige `identity`); esquema de 7 raças **não inclui `parda`** nem taxonomia IBGE; distribuição majoritariamente Flickr/Global North; rótulo percebido ≠ auto-declaração exigida por 5.2.2.1 |
| **[RFW — Racial Faces in-the-Wild](http://whdeng.cn/RFW/testing.html)** ([paper](https://arxiv.org/abs/1812.00194)) | **EULA por e-mail institucional, não-comercial, sem redistribuição**; ~40k imagens, ~3k identidades por subconjunto, **6.000 pares de verificação** por grupo (Caucasian, African, Asian, Indian); herda coleta sem consentimento de MS-Celeb-1M; rótulos raciais atribuídos em parte por Face++ | Benchmark de verificação 1:1 com pares prontos por grupo | Quatro categorias **não mapeiam para branco/preto/pardo/amarelo/indígena**; seleção de pares controla pose/idade/gênero mas não iluminação/qualidade de captura brasileira; **uso policial/comercial vedado** |
| **[BUPT-Balancedface](http://www.whdeng.cn/RFW/Trainingdataste.html)** ([paper](https://arxiv.org/abs/1911.10692)) | **Não-comercial mediante solicitação** (mesmo processo RFW); 1,3M imagens / 28k celebridades, ~7k identidades por raça; derivado de MS-Celeb-1M + downloads web; **sem consentimento**; rótulos de nacionalidade/FreeBase/Face++ | Treinamento/estudo de balanceamento **em pesquisa**, não evidência operacional | Não é conjunto de avaliação com pares/identidades auditáveis no formato do CSV; celebridades ocidentais; não representativo do Brasil; MS-Celeb-1M foi descontinuado por questões de consentimento |
| **[DemogPairs](https://ihupont.github.io/publications/2019-05-16-demogpairs)** | **Não-comercial, sem reprodução/redistribuição**; 10,8k imagens e 58,3M pares em folds balanceados (Asian/Black/White × F/M) | Análise de deslocamento de score por gênero×etnia com pares pré-definidos | Somente 3 grupos raciais; sem parda/indígena; sem consentimento explícito documentado |
| **[BFW — Balanced Faces in the Wild](https://arxiv.org/abs/2103.09118)** | Uso em **pesquisa não-comercial** (licença de dados restrita; código BSD-3); 8 subgrupos 4 etnias × 2 gêneros, derivado de VGGFace2 | Verificação balanceada | Mesma limitação taxonômica Global North |
| **[Casual Conversations v1 / v2](https://ai.meta.com/datasets/casual-conversations-dataset/) / [v2](https://ai.meta.com/datasets/casual-conversations-v2-dataset/)** | **Acordo limitado de uso** (v1: avaliação apenas, treino proibido nos rótulos; v2: inclusão de **Brasil**, entre 7 países); participantes **pagos e consentidos**; auto-relato de idade/gênero + tom de pele anotado em Fitzpatrick/Monk | Referência de **consentimento** e de rótulo auto-declarado; v2 tem presença brasileira | Vídeos controlados (~1 min), não captura operacional de câmera pública; não é benchmark de identidade 1:N; licença restrita |
| **[UFPR-PEs](https://github.com/UFPR-IPASP-PR/UFPR-PEs)** ([paper SIBGRAPI 2026, arXiv:2608.30688](https://arxiv.org/abs/2608.30688)) | **Uso acadêmico não-comercial mediante acordo** ([license-agreement.md](https://github.com/UFPR-IPASP-PR/UFPR-PEs/blob/main/license-agreement.md)); em construção: 5.103 identidades, 547.519 imagens de query, 70.861 de galeria | **Melhor opção para contexto brasileiro**: rótulos **auto-declarados** em registros oficiais do TSE segundo categorias **IBGE (branco, preto, pardo, amarelo, indígena)**, com `parda` (~45% da população) e frames 360p–720p H.264 de vídeo público | Políticos eleitos (não amostra representativa da população geral); vídeo comprimido e condições não controladas → **diferença de qualidade confunde com demografia** (o próprio artigo mostra que os gaps variam substancialmente com dificuldade visual); uso não-comercial |
| **[FARFACE / Global South](https://ojs.aaai.org/index.php/AIES/article/view/31666)** ([arXiv:2407.15810](https://arxiv.org/abs/2407.15810)) | Benchmark auditável de 8 países, >50% Global South | Estudo de domínio não-ocidental e adversarial | Verificar termos de uso antes de redistribuir; não substitui dados operacionais brasileiros |

**Síntese para o TCC:** o conjunto hoje referido no README (FairFace + RFW + BUPT-Balancedface) **não permite afirmação sobre a população brasileira** — nem por taxonomia (ausência de `parda`/IBGE), nem por proveniência (rótulos percebidos/Face++, sem consentimento), nem por domínio de captura. Para qualquer afirmação Brasil-específica, o caminho cientificamente defensável é **UFPR-PEs (com acordo e controle de dificuldade/qualidade)** ou coleta própria consentida com rótulos auto-declarados, mais terceira parte validadora (CNDH 17/2025, art. 4º §2º).

---

## 6. Conjunto mínimo defensável (métrica + gráfico + teste)

**Métricas mínimas (1:1 e 1:N, sempre com IC 95% e `n`):**
1. `FMR_i` / `FNMR_i` **intra-grupo** em limiar único declarado + `FMR_ij` inter-grupo separado;
2. FPD/FND (diferença em pp e razão, sem `inf`) + IC bootstrap por sujeito;
3. Gini, MXOG (maior FMR / média geométrica), AEM (quando >2 grupos);
4. Deslocamento de score: mediana, IQR, média de `mated` e `non-mated` por grupo + teste de diferença com IC;
5. `FPIR` e `FNIR` no 1:N a limiar único (e `rank-1` rotulado como T=0/R=1, separadamente);
6. FTE, FTA, duração de transação (mediana/IQR/P95) por grupo;
7. EER/AUC **apenas como contexto**, nunca como manchete operacional.

**Gráficos mínimos (5 obrigatórios):** DET probit por grupo com limiar marcado · densidade/violin de scores por grupo com limiar · forest plot de FAR/FRR e disparidades com IC 95% · heatmap `group1 × group2` de FMR · FAR/FRR vs threshold com linha de alvo e resolução mínima anotada.

**Testes permanentes mínimos:** A1–A10 acima, com foco em `bootstrap_ci` efetivamente usado, separação intra/inter-grupo, tratamento de zero, resolução de FAR, ausência de `inf`, e geração offline de CSV/TXT/PNG com dados sintéticos.

---

## 7. O que **NÃO** afirmar (texto sugerido para README / relatório)

> - "Os scripts são **conformes** à ISO/IEC 19795-6:2012 ou à ISO/IEC 19795-10:2024." → **Não afirmar.** São avaliações tecnológicas/cenário de pares e galerias estáticas que reutilizam conceitos das normas; não há plano operacional, ground truth independente, FTE/FTA, tempo de transação, incerteza nem relatório padronizado.
> - "A taxa de erro operacional é FAR = x% / FRR = y%." → Em operação real sem *ground truth* independente, reportar **taxa de rejeição/aceitação do sistema**; FAR/FRR/FMR/FNMR só com *ground truth* estabelecido por observação/controle externo (19795-6 §5.2, §6.4.3.2).
> - "A curva ROC/DET descreve o desempenho em todos os limiares da operação." → Não em teste operacional puro: a captura para no limiar operacional e o comportamento do sujeito pode mudar (nota §6.4.3.2); a curva aqui é de reprocessamento *offline* de pares.
> - "O modelo tem FAR = 0 para o grupo G" ou "atingimos FAR ≤ 10⁻⁴" sem `n_impostores` suficiente → com `n` comparações, zero erros implica apenas limite superior 95% ≈ `3/n`; `target_far` abaixo da resolução da amostra não é mensurável.
> - "Limiares diferentes por grupo resolvem o viés" ou "um limiar único é inequitativo no Brasil" → A 19795-10 §7.4.5 exige declarar a **política de gestão de limiares**; a adoção de limiares distintos por demografia é *differential treatment* (3.7) com implicações legais/éticas, e o NIST FRTE 1:N mantém limiar único por necessidade operacional. Sem dados brasileiros representativos, nenhuma conclusão sobre o Brasil.
> - "Raça/etnia/gênero foram inferidos da face" ou "FairFace/RFW/BUPT fornecem ground truth demográfico nos termos da ISO" → A 19795-10 §5.2.1 desaconselha inferir pertencimento diretamente da amostra biométrica; rótulos percebidos ou atribuídos por API devem ser declarados como proveniência limitada, não como auto-relato/DNA (§5.2.2.1).
> - "Há viés discriminatório / o algoritmo é racista" a partir de disparidade de score ou erro → diferença mensurável é *differential performance*, não prova de discriminação intencional nem de causalidade; qualidade de imagem, iluminação, pose, compressão e co-variáveis são confundidores documentados.
> - "AUC/EER comprovam equivalência entre modelos ou grupos" → AUC integral pondera regiões onde o sistema não opera e pode inverter a ordenação no regime de baixo FMR; usar DET + erro a FAR fixo + ICs.
> - "Podemos usar FairFace/RFW/BUPT em produto ou vigilância policial" → licenças CC BY 4.0 (com consentimento ausente) ou EULAs não-comerciais não autorizam uso comercial/policial; dados biométricos são sensíveis (LGPD) e a Resolução CNDH 17/2025 recomenda validação por terceira parte e relatório público de impacto.

---

## 8. Referências (links para conferência)

**Normas e adoção oficial**
- ISO/IEC 19795-6:2012 — https://www.iso.org/standard/50873.html · preview oficial: https://cdn.standards.iteh.ai/samples/50873/6e8f0c90c65145418d3c11cb7bda2be6/ISO-IEC-19795-6-2012.pdf
- ГОСТ Р ИСО/МЭК 19795-6-2015 (adoção nacional integral, texto da Cláusula 6 e Anexos A–G) — https://files.stroyinf.ru/Data/604/60490.pdf
- ISO/IEC 19795-10:2024 — https://www.iso.org/standard/81223.html · preview oficial: https://cdn.standards.iteh.ai/samples/81223/8931fe971d6c4fd19d620f20c1fcac10/ISO-IEC-19795-10-2024.pdf

**NIST / metodologia**
- FRTE 1:1 — https://pages.nist.gov/frvt/html/frvt11.html ; FRTE 1:N (Gini, MXOG, timing, limiar único) — https://pages.nist.gov/frvt/html/frvt1N.html ; Demographic Effects — https://pages.nist.gov/frvt/html/frvt_demographics.html
- NIST IR 8280 (Demographic Effects) — https://nvlpubs.nist.gov/nistpubs/ir/2019/nist.ir.8280.pdf ; Anexo 15 (score distributions, violin, 108M impostores) — https://pages.nist.gov/frvt/reports/demographics/annexes/annex_15.pdf
- NIST IR 8429 (Summarizing Demographic Differentials; FDR, razões, média geométrica, Gini, FMR intra-grupo) — https://pages.nist.gov/frvt/reports/demographics/nistir_8429.pdf · DOI https://doi.org/10.6028/NIST.IR.8429
- NIST IR 8525 — https://nvlpubs.nist.gov/nistpubs/ir/2024/NIST.IR.8525.pdf
- *Performance Measures for Binary Detectors: A Practitioner's Field Guide* (DET probit, bootstrap, incerteza) — https://ai-challenges.nist.gov/uassets/metrics.pdf
- Martin et al. (1997), DET — https://www.isca-archive.org/eurospeech_1997/martin97b_eurospeech.pdf

**Papers e revisões**
- Ahmed & Imtiaz, *Beyond ROC-AUC: Operating-Point Performance Reporting for Biometric Verification* — https://arxiv.org/abs/2606.20680
- Kotwal & Marcel, *Review of Demographic Fairness in Face Recognition* — https://arxiv.org/abs/2502.02309
- Diano et al., *UFPR-PEs: A Brazilian Face Recognition Benchmark with Self-Declared Race/Color Labels* (SIBGRAPI 2026) — https://arxiv.org/abs/2608.30688
- Jaiswal et al., *Breaking the Global North Stereotype (FARFACE)* (AIES/AAAI) — https://ojs.aaai.org/index.php/AIES/article/view/31666 · https://arxiv.org/abs/2407.15810

**Datasets e licenças**
- FairFace — https://github.com/joojs/fairface (CC BY 4.0) ; RFW — http://whdeng.cn/RFW/testing.html ; BUPT-Balancedface — http://www.whdeng.cn/RFW/Trainingdataste.html ; DemogPairs — https://ihupont.github.io/publications/2019-05-16-demogpairs ; BFW — https://arxiv.org/abs/2103.09118 ; Casual Conversations v1/v2 — https://ai.meta.com/datasets/casual-conversations-dataset/ e https://ai.meta.com/datasets/casual-conversations-v2-dataset/ ; UFPR-PEs — https://github.com/UFPR-IPASP-PR/UFPR-PEs ; catálogo de licenças/consentimento — https://www.3fa.ca/learn/datasets-and-models e https://face-benchmark.org/face-recognition/datasets-and-consent

**Brasil**
- Resolução CNDH nº 17/2025 — https://www.gov.br/participamaisbrasil/resolucao-dispoe-sobre-uso-de-tecnologias-de-reconhecimento-facial-em-espacos-publicos-dos-estados-e-df ; Cartilha CNDH — https://www.gov.br/mdh/pt-br/assuntos/noticias/2026/dezembro/cndh-empossa-conselheiros-para-o-bienio-202620132028-em-reuniao-que-marca-os-78-anos-da-declaracao-universal-dos-direitos-humanos/cndh-cartilha-reconhecimento-facial.pdf

**Arquivos locais auditados:** `E:/PROJETOS/tcc-reconhecimento-facial/tests/fairness_audit/{README.MD,metrics.py,common.py,data_loader.py,audit_global.py,audit_demographic.py,audit_thresholds.py,audit_1toN.py}` e `tests/test_fairness_audit_common.py`.
