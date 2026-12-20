## ✅ Como usar

1. **Prepare um CSV** com colunas `image_path`, `identity` e `demographic_group`. Exemplo (FairFace):
   ```csv
   image_path,identity,demographic_group
   fotos/joao_1.jpg,joao,White
   fotos/joao_2.jpg,joao,White
   fotos/maria_1.jpg,maria,Black
   ...
   ```
2. **Instale as dependências** (a partir da raiz do repo): `pip install -r tests/fairness_audit/requirements_fairness.txt`.
3. **Execute cada teste** (da raiz do repo, `E:/PROJETOS/tcc-reconhecimento-facial`):
   ```bash
   python tests/fairness_audit/audit_global.py --csv dados.csv --base-dir ./fotos --model auraface --seed 42
   python tests/fairness_audit/audit_demographic.py --csv dados.csv --base-dir ./fotos --model auraface --seed 42
   python tests/fairness_audit/audit_thresholds.py --csv dados.csv --base-dir ./fotos --target-far 1e-4 --model auraface --seed 42
   # Para 1:N, forneça CSVs separados de galeria e queries
   python tests/fairness_audit/audit_1toN.py --gallery-csv galeria.csv --query-csv queries.csv --base-dir ./fotos --model auraface --multi-face-policy largest
   ```
   - `--model`: `auraface` (padrão) ou `arcface` (permite comparar os dois).
   - `--seed`: semente da amostragem de pares (genuínos/impostores); a amostra é aleatória e reprodutível, não segue a ordem do CSV.
   - `--multi-face-policy` (1:N): `largest` (padrão, usa a maior bbox), `skip` (ignora a imagem) ou `error` (aborta). A política e as contagens ficam registradas em `*_run_info.txt`.

Os resultados (CSV, PNG, TXT) são salvos sob `results/fairness_audit/` por padrão (prefixo controlado por `--output`; o diretório é criado automaticamente). O teste 2 calcula disparidades entre os grupos presentes no CSV, no espírito da ISO/IEC 19795-10; o teste 3 calcula, para cada grupo, o threshold necessário para atingir um FAR alvo (`--target-far`), o que permite verificar se um threshold único é adequado aos grupos avaliados. O script não faz afirmações sobre a população brasileira: isso dependeria de um CSV com grupos demográficos brasileiros representativos e de análise estatística adicional. No 1:N, métricas de acerto/rejeição separam probes **in-gallery** (closed-set, rank-1) de probes **not-in-gallery** (open-set: rejeição correta não é erro).

# Auditoria de fairness (Viés Demográfico) — ISO/IEC 19795

Scripts para auditoria de viés demográfico do reconhecimento facial (gênero/etnia/idade), com foco em ArcFace e AuraFace neste projeto.

## Base legal / técnica
- **ISO/IEC 19795-6:2012** — metodologia e relatórios para **avaliação operacional** de sistemas biométricos (métricas como FAR/FRR e taxas de identificação). Não cobre testes de laboratório nem testes de vulnerabilidade; os scripts deste diretório usam seus conceitos de métrica e reporte, não um protocolo operacional completo.
- **ISO/IEC 19795-10:2024** — estimativa e reporte da variação de desempenho entre grupos demográficos (failure-to-enrol, failure-to-acquire, deslocamento de scores, taxas de erro, tempo de processamento e incerteza estatística). Um único threshold global pode ser inadequado para populações heterogêneas; para afirmar isso sobre o Brasil seria preciso um conjunto de dados brasileiro representativo, que este repo não contém.

Métricas: **FAR** (aceita impostor), **FRR** (rejeita genuíno), **EER** (ponto FAR=FRR), **AUC/ROC**. Disparidade: diferença e razão max/min entre grupos.

## O que cada teste responde
1. **`audit_global.py`** — desempenho global (curva ROC, EER, FAR/FRR no EER).
2. **`audit_demographic.py`** — FAR/FRR/EER por grupo demográfico + disparidades (ISO 19795-10).
3. **`audit_thresholds.py`** — threshold necessário por grupo para um FAR alvo (ex.: 1e-4), mostrando que um limiar único não serve igual para todos.
4. **`audit_1toN.py`** — identificação 1:N por grupo (rank-1 no closed-set e taxa de falsa aceitação), separando probes presentes/ausentes na galeria.

## Datasets recomendados (escolha e documente)
- **FairFace** (derivado do YFCC-100M, Flickr) — ~108k faces, rótulos balanceados de raça/gênero/idade. Bom para equilíbrio demográfico. Licença: CC BY 4.0 (atribuição).
- **RFW (Racial Faces in-the-Wild)** — pares genuínos/impostores por grupo racial (Caucasian, African, Asian, Indian). Bom para viés racial em verificação.
- **BUPT-Balancedface** — treino balanceado por raça (atenção a termos de uso/redistribuição).

> Observação: use apenas imagens com licença/consentimento compatível; dados de rostos são sensíveis. Registre a origem no relatório.

## GPU (opcional)

Para rodar as auditorias com GPU, use a venv separada `.venv-gpu` e `requirements-gpu.txt` (lista congelada, `onnxruntime-gpu[cuda,cudnn]==1.32.0`, [PyPI](https://pypi.org/project/onnxruntime-gpu/1.32.0/)). Instale com `PIP_NO_DEPS=1`: sem isso o `insightface` puxa o `onnxruntime` CPU e sobrescreve o módulo GPU ([instalação oficial](https://onnxruntime.ai/docs/install/)).

```powershell
python -m venv .venv-gpu
$env:PIP_NO_DEPS='1'
.\.venv-gpu\Scripts\python -m pip install --no-cache-dir -r requirements-gpu.txt
```

`onnxruntime-gpu` 1.32.0 é build CUDA 13.0 / cuDNN 9 e exige driver 13.0 ou superior; desde a versão 1.27 esse é o padrão do PyPI ([requisitos do provider CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)). O driver desta máquina informa CUDA 13.4, portanto atende. O extras `[cuda,cudnn]` traz as DLLs via pip ([guia de instalação](https://onnxruntime.ai/docs/install/)); para CUDA 12.x use build separado, com 12.8 ou superior.

Os quatro scripts aceitam `--model arcface` ou `--model auraface` e `--device cpu`, `cuda` ou `auto` (`auto` usa GPU se disponível). Exemplo:

```bash
.venv-gpu\Scripts\python.exe tests/fairness_audit/audit_global.py --csv dados.csv --model auraface --device cuda
.venv-gpu\Scripts\python.exe tests/fairness_audit/audit_1toN.py --gallery-csv galeria.csv --query-csv queries.csv --model arcface --device auto
```

Para confirmar o uso da GPU, verifique o **provider efetivo** registrado no relatório (por exemplo, `CUDAExecutionProvider`); um pedido de CUDA pode cair para CPU se o provider não existir. Validação real nesta máquina: `buffalo_l` foi baixado com autorização e, em smoke com `.venv-gpu`, `--device cpu` resultou em `cpu (CPUExecutionProvider)` e `--device cuda` em `cuda (CUDAExecutionProvider, CPUExecutionProvider)`, com embeddings `(2, 512)` normalizados; AuraFace também foi validado em CPU e CUDA. Datasets e demais pesos continuam sem download sem pedido explícito. `torch` no `requirements-gpu.txt` é opcional e serve só ao fine-tuning, não à inferência das auditorias.

## Estrutura esperada do CSV
`image_path,identity,demographic_group` (caminho relativo a `--base-dir` ou absoluto). Para 1:N: um CSV de galeria e outro de queries (mesmas colunas).
