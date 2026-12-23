# Guia de Testes — ArcFace + AuraFace (datasets)

Meta: testar **arcface** e **auraface** nos mesmos datasets e ver resultados. Sem commit/push. Nenhum download é feito sem sua autorização.

## 1) GPU (opcional)

Ambiente separado: `.venv-gpu`, criado com `python -m venv .venv-gpu` e dependências de `requirements-gpu.txt` (lista congelada, com `onnxruntime-gpu[cuda,cudnn]==1.32.0`). Instale sempre com `PIP_NO_DEPS=1`: sem isso o `insightface` puxa o `onnxruntime` CPU e sobrescreve o módulo GPU.

```powershell
python -m venv .venv-gpu
$env:PIP_NO_DEPS='1'
.\.venv-gpu\Scripts\python -m pip install --no-cache-dir -r requirements-gpu.txt
```

Fontes: [PyPI onnxruntime-gpu 1.32.0](https://pypi.org/project/onnxruntime-gpu/1.32.0/) e [instalação oficial ONNX Runtime](https://onnxruntime.ai/docs/install/).

`onnxruntime-gpu` 1.32.0 é build CUDA 13.0 / cuDNN 9 e exige driver 13.0 ou superior; desde a versão 1.27 esse é o padrão do PyPI ([requisitos do provider CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)). O driver desta máquina informa CUDA 13.4, portanto atende. O extras `[cuda,cudnn]` traz as DLLs via pip ([guia de instalação](https://onnxruntime.ai/docs/install/)); para CUDA 12.x use build separado, com 12.8 ou superior.

Comandos para os dois modelos (`verify` e `evaluate` aceitam `--device cpu`, `cuda` ou `auto`; `auto` usa GPU se disponível):

```powershell
python -m src.main verify --model arcface --device cuda --benchmarks lfw --data-dir data/verification
python -m src.main verify --model auraface --device cuda --benchmarks lfw --data-dir data/verification
python -m src.main evaluate --splits data/lfw/splits.json --model arcface --device auto
python -m src.main evaluate --splits data/lfw/splits.json --model auraface --device auto
```

Nos relatórios de verificação, confira o campo `device`: ele registra o **provider efetivo** (por exemplo, `CUDAExecutionProvider`), não só o pedido. `torch` no `requirements-gpu.txt` é opcional e usado apenas no fine-tuning; a inferência não depende dele.

## 2) Pré-requisitos
- Projeto: raiz do repositório (branch `merge-arcface-auraface`). Para rodar os comandos, entre na pasta onde o repositório foi clonado.
- Python + deps: `pip install -r requirements.txt` (venv recomendado). Observação: a `.venv` do projeto pode estar quebrada; se falhar, crie uma venv nova.
- Pesos (já esperados pelo código):
  - AuraFace: `Models/glintr100.onnx` (261 MB, Apache-2.0, [fal/AuraFace-v1](https://huggingface.co/fal/AuraFace-v1)) + `Models/face_detection_yunet_2023mar.onnx` (YuNet, MIT, [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)). O `.bat` pode falhar no PowerShell; alternativa: `curl -fL -o Models/glintr100.onnx https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx` (YuNet: mesma URL do README do OpenCV Zoo). No Linux/macOS, `download_auraFace_weights.sh` está registrado com bit executável (modo `100755`); também pode ser rodado com `bash download_auraFace_weights.sh`.
  - ArcFace (InsightFace): o `buffalo_l` (~344 MB) **já foi baixado nesta máquina com autorização do usuário** e está em `~/.insightface/models/buffalo_l`. Smoke real em `.venv-gpu`: `--device cpu` resultou em `cpu (CPUExecutionProvider)` e `--device cuda` em `cuda (CUDAExecutionProvider, CPUExecutionProvider)`, com embeddings `(2, 512)` normalizados. AuraFace também foi validado em CPU e CUDA. Os demais datasets e pesos continuam sem download sem pedido explícito.
- Regra: **não misture** modelos/galerias. Scores/limiares **não são comparáveis** entre modelos. `DEFAULT_THRESHOLD=0.5` é o padrão em `src/evaluation.py`; `0.45` é limiar provisório usado só em fairness/AuraFace 1:N (não calibrado).

## 3) Datasets possíveis (lista) — download só com permissão

| Dataset | Tipo | Suportado pelo CLI | Tamanho aprox. | Acesso/licença (resumo) | Download |
|---|---|---:|---:|---|---|
| LFW (Labeled Faces in the Wild) | 1:1 (`.bin`) e 1:N (gallery/query) | Sim: `verify` + `prepare-lfw`/`evaluate` | ~172–181 MB (tgz); 13.233 imgs / 5.749 ids | Público; uso acadêmico, citar Huang et al. 2007 (termos de imagem não claros) | Sim (precisa permissão) |
| CFP-FP | 1:1 (`.bin`) | Sim: `verify` | 7.000 imgs / 500 ids (bin no pacote InsightFace) | Público para pesquisa; pacote InsightFace uso não comercial | Sim |
| AgeDB-30 | 1:1 (`.bin`) | Sim: `verify` | 16.488 imgs / 568 ids | Público para pesquisa; uso não comercial | Sim |
| CALFW | 1:1 (`.bin`) | Sim: `verify` | ~12.174 imgs / 5.749 ids (cross-age) | Público para pesquisa; uso não comercial | Sim |
| CPLFW | 1:1 (`.bin`) | Sim: `verify` | ~11.652 imgs / 5.749 ids (cross-pose) | Público para pesquisa; uso não comercial | Sim |
| CelebA / CelebA-HQ (famosos) | 1:N | Não direto (converter p/ pastas por identidade) | 202.599 imgs (CelebA) / 30k (HQ) | Não comercial/pesquisa; não redistribuir; rótulos de identidade só mediante solicitação | Sim + conversão manual |
| VGGFace2 subset (famosos) | 1:N / 1:1 | Não direto | grande (subset teste 500 ids) | Artigo no arXiv marca CC BY 4.0, mas o site da VGG não declara o mesmo termo para os arquivos; confirme antes de usar; links oficiais indisponíveis (espelho) | Sim (espelho) |

**Galeria de pessoas famosas (recomendada, já suportada):** LFW — as identidades são celebridades; o `prepare-lfw` cria `data/lfw/gallery` e `data/lfw/query` automaticamente. Alternativa manual: `data/gallery_famosos/<Nome>/foto.jpg`.

## 4) Autorização de download (PEDIR ANTES)
Nada abaixo baixa nada até você autorizar. Responda com o que autoriza:
- [ ] Baixar LFW (`prepare-lfw`, ~172–181 MB, fonte figshare)
- [ ] Baixar benchmarks `.bin` LFW/CFP-FP/AgeDB-30/CALFW/CPLFW (`prepare-verification --source huggingface`)
- [x] `buffalo_l` (ArcFace) já baixado com autorização e validado em CPU/GPU nesta máquina
- [ ] Baixar pesos AuraFace (`download_auraFace_weights.bat`)
- [ ] Outro (especificar): CelebA / VGGFace2

## 5) Como rodar (por dataset) — comparar arcface vs auraface

> Rodar no diretório do projeto. Troque `<modelo>` por `arcface` ou `auraface`. Use o mesmo dataset/comando para os dois.

### 5.1 Verificação 1:1 (LFW, CFP-FP, AgeDB-30, CALFW, CPLFW) — `.bin`
Preparar (só após autorização de download):
```powershell
cd <raiz-do-repositorio>
python -m src.main prepare-verification --benchmarks lfw cfp_fp agedb_30 calfw cplfw --output data/verification --source huggingface
```
(Alternativa sem rede: `--source archive --archive <arquivo_ou_pasta_faces_emore>` / `--source local`.)

Rodar (um modelo por vez, mesmos benchmarks):
```powershell
python -m src.main verify --model arcface --benchmarks lfw cfp_fp agedb_30 calfw cplfw --data-dir data/verification --output-dir results/verification --flip
python -m src.main verify --model auraface --benchmarks lfw cfp_fp agedb_30 calfw cplfw --data-dir data/verification --output-dir results/verification --flip
```

### 5.2 LFW 1:N (galeria/query) — pessoas famosas
Preparar (só após autorização):
```powershell
python -m src.main prepare-lfw --root data/lfw
```
(Alternativas: `--no-download` se `data/lfw/raw` já existir; `--archive <lfw.tgz>`.)

Avaliar (calibra limiar na validação e mede no teste; mesmo split para os dois modelos):
```powershell
python -m src.main evaluate --splits data/lfw/splits.json --model arcface --metrics-csv results/metrics.csv --output-json results/evaluation_arcface.json --output-detail-csv results/evaluation_arcface_detail.csv
python -m src.main evaluate --splits data/lfw/splits.json --model auraface --metrics-csv results/metrics.csv --output-json results/evaluation_auraface.json --output-detail-csv results/evaluation_auraface_detail.csv
```

### 5.3 Galeria de famosos (manual / smoke test)
Estrutura: `data/gallery_famosos/<Nome>/foto.jpg` (exemplo já criado em `data/gallery_famosos/README.md`).
```powershell
# enroll (mesmo modelo no enroll e no identify)
python -m src.main enroll --gallery data/gallery_famosos --output results/gallery_famosos_arcface.npz --model arcface
python -m src.main identify --image <foto_consulta.jpg> --index results/gallery_famosos_arcface.npz --model arcface --output-json results/identification_arcface.json --output-figure results/identification_arcface.png

python -m src.main enroll --gallery data/gallery_famosos --output results/gallery_famosos_auraface.npz --model auraface
python -m src.main identify --image <foto_consulta.jpg> --index results/gallery_famosos_auraface.npz --model auraface --output-json results/identification_auraface.json --output-figure results/identification_auraface.png
```

## 6) Onde ver os resultados
- Verificação 1:1: `results/verification/<modelo>/summary.csv` e `summary.json` (tabela por benchmark) + `<benchmark>.json/.csv` e ROC (`--roc`).
- Avaliação 1:N (LFW): `results/metrics.csv` (acumulado), `results/evaluation_<modelo>.json` (resumo), `results/evaluation_<modelo>_detail.csv` (por query).
- Identify (galeria): `results/identification*.json` (sem embedding) e `results/identification*.png` (figura).
- Índices de galeria: `results/gallery*.npz` (não versionar).

## 7) Lacunas conhecidas (confirmadas no código)
- `evaluate/prepare-lfw` são focados no layout LFW; CelebA/VGGFace2 exigem conversão manual para pastas por identidade.
- `insightface/buffalo_l` já está baixado em `~/.insightface/models/buffalo_l` nesta máquina (autorização prévia do usuário) e foi validado em CPU e GPU; em outra máquina, trate o download como sujeito a permissão.
- `.venv` do projeto pode estar quebrada; dependências pesadas (torch/insightface/onnxruntime) precisam estar instaladas.
- Limiar 0.45 é provisório/não calibrado; calibre por modelo/dataset.

## 8) Checklist de fechamento do ciclo
- [ ] Datasets listados e permissão de download registrada.
- [ ] `verify` rodado para arcface e auraface nos `.bin` disponíveis (resultados em `results/verification/<modelo>/`).
- [ ] `evaluate` 1:N rodado para arcface e auraface no LFW (métricas em `results/`).
- [ ] Galeria de famosos testada (LFW ou `data/gallery_famosos/`) para os dois modelos.
- [ ] Guia validado (comandos executam e caminhos de resultado conferem).
