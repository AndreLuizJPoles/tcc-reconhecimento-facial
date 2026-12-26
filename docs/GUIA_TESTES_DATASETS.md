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
| CelebA / CelebA-HQ (famosos) | 1:N | Sim: `prepare-dataset --dataset celeba` / `celeba_hq` + `evaluate` | 202.599 imgs (CelebA) / 30k (HQ) | Não comercial/pesquisa; não redistribuir; rótulos de identidade só mediante solicitação; citar Liu et al. 2015 / Cao et al. 2018 | Manual (local) |
| VGGFace2 subset (famosos) | 1:N | Sim: `prepare-dataset --dataset vggface2` + `evaluate` | grande (subset teste 500 ids) | Uso acadêmico/não comercial; divergência de termos entre arXiv e site da VGG, **não** afirmar CC BY 4.0 dos arquivos; links oficiais indisponíveis (espelho) | Manual (local) |
| FaceScrub (famosos) | 1:N | Sim: `prepare-dataset --dataset facescrub` + `evaluate` | ~106k imgs, ~530 ids (actors/actresses) | CC BY-NC-ND 3.0 conforme site oficial; uso restrito à pesquisa, sem redistribuição; site exige formulário de senha | Manual (local) |

**Galeria de pessoas famosas (recomendada, já suportada):** LFW — as identidades são celebridades; o `prepare-lfw` cria `data/lfw/gallery` e `data/lfw/query` automaticamente. Alternativa manual: `data/gallery_famosos/<Nome>/foto.jpg`.

## 4) Autorização de download (PEDIR ANTES)
Nada abaixo baixa nada até você autorizar. Responda com o que autoriza:
- [ ] Baixar LFW (`prepare-lfw`, ~172–181 MB, fonte figshare)
- [ ] Baixar benchmarks `.bin` LFW/CFP-FP/AgeDB-30/CALFW/CPLFW (`prepare-verification --source huggingface`)
- [x] `buffalo_l` (ArcFace) já baixado com autorização e validado em CPU/GPU nesta máquina
- [ ] Baixar pesos AuraFace (`download_auraFace_weights.bat`)
- [ ] Outro (especificar): CelebA / CelebA-HQ / VGGFace2 / FaceScrub (download manual, sem redistribuição)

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
- `prepare-dataset` faz auto-download (padrão quando `--raw-dir` é omitido; também com `--download`) **somente para `lfw`** (`lfw.tgz` do Figshare via `src/data/lfw.py`). CelebA, CelebA-HQ, VGGFace2, FaceScrub e `generic` exigem `--raw-dir` com dados locais: o CLI falha com mensagem clara apontando a página oficial, sem criar pastas vazias. Use `--no-download` para garantir que nada saia na rede.
- Os benchmarks `.bin` 1:1 (`lfw`, `cfp_fp`, `agedb_30`, `calfw`, `cplfw`) não entram no `prepare-dataset`: são baixados via `prepare-verification` (espelho público HuggingFace `Icar/val_sets`) e avaliados com `verify` (seção 5.1). Para 1:N com download automático use `prepare-dataset --dataset lfw`.
- Os cinco `.bin` de verificação 1:1 (`lfw`, `cfp_fp`, `agedb_30`, `calfw`, `cplfw`) já são cobertos por `VERIFICATION_BENCHMARKS` / `prepare-verification` / `verify` (seção 4.1), sem depender de `prepare-lfw`.
- `insightface/buffalo_l` já está baixado em `~/.insightface/models/buffalo_l` nesta máquina (autorização prévia do usuário) e foi validado em CPU e GPU; em outra máquina, trate o download como sujeito a permissão.
- `.venv` do projeto pode estar quebrada; dependências pesadas (torch/insightface/onnxruntime) precisam estar instaladas.
- Limiar 0.45 é provisório/não calibrado; calibre por modelo/dataset.

## 8) Adaptação para outros datasets 1:N

`prepare-dataset` converte um dataset para `<root>/splits.json` no **mesmo formato** do `prepare-lfw` (`train_adapter`, `val`, `test` com galeria/queries), com saída padrão em `data/<dataset>/` (ignorada pelo Git). Depois, `evaluate` e `train-adapter` rodam sem alteração de código.

**Decisão de download (sem redistribuição):** auto-download confiável apenas para LFW (`prepare-dataset --dataset lfw`, `lfw.tgz` Figshare CC BY 4.0) e para os 5 `.bin` 1:1 via `prepare-verification` (espelho público HuggingFace `Icar/val_sets`). Todos os demais são manuais com `--raw-dir`, por portão de registro, acordo de identidades ou links oficiais indisponíveis (`celeba`, `celeba_hq`, `vggface2`, `facescrub`, `generic`). Atenção: `prepare-dataset` baixa automaticamente quando `--raw-dir` é omitido (salvo `--no-download`); portanto passe `--raw-dir` ou `--no-download` para garantir que nenhuma rede seja tocada. Todos os comandos de datasets manuais neste guia usam `--raw-dir`.

```powershell
# Comando simples (após autorizar o download do LFW)
python -m src.main prepare-dataset --dataset lfw
python -m src.main evaluate --splits data/lfw/splits.json --model arcface
```

**CelebA** (Liu et al. 2015): download **manual** em [página oficial da MMLAB](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) (Google Drive/Baidu; o link antigo `images_align_celeba.zip` retorna 404, e as identidades só são liberadas "upon request"). Imagens em `<raw>/img_align_celeba/` (ou `img_celeba/`) e anotação em `<raw>/Anno/identity_CelebA.txt` (aceita também `<raw>/identity_CelebA.txt`), uma linha por imagem no formato `<arquivo> <id>`, ex.: `000001.jpg 2880`. **CelebA-HQ** (Cao et al. 2018) usa o mesmo conversor plano, com `<raw>/CelebA-HQ-img/` (30k jpg) e `<raw>/CelebA-HQ-identity.txt` (`<arquivo> <id>`), download manual por herdar o acordo CelebA / exigir registro no TFDS. Não é pasta-por-identidade.

```powershell
python -m src.main prepare-dataset --dataset celeba --raw-dir <pasta-do-celeba> --root data/celeba --min-images 3 --seed 42
python -m src.main evaluate --splits data/celeba/splits.json --model arcface --metrics-csv results/metrics.csv --output-json results/evaluation_celeba_arcface.json --output-detail-csv results/evaluation_celeba_arcface_detail.csv

python -m src.main prepare-dataset --dataset celeba_hq --raw-dir <pasta-do-celeba-hq> --root data/celeba_hq --min-images 3 --seed 42
python -m src.main evaluate --splits data/celeba_hq/splits.json --model auraface --metrics-csv results/metrics.csv --output-json results/evaluation_celeba_hq_auraface.json --output-detail-csv results/evaluation_celeba_hq_auraface_detail.csv
```

**VGGFace2 subset**: pastas `train/` e `test/` com subpastas por identidade (`n000001/0001_01.jpg`). O layout `generic` atende se `--raw-dir` apontar para `<VGGFace2>/test` (ou `train`); apontando para a raiz com subpasta `test/`, `test/` é usada por padrão.

```powershell
python -m src.main prepare-dataset --dataset vggface2 --raw-dir <VGGFace2>/test --root data/vggface2 --min-images 3 --seed 42
python -m src.main train-adapter --splits data/vggface2/splits.json --output results/adapters/vggface2_linear.pt --device cpu
python -m src.main evaluate --splits data/vggface2/splits.json --model arcface --adapter results/adapters/vggface2_linear.pt --metrics-csv results/metrics.csv --output-json results/evaluation_vggface2_arcface.json --output-detail-csv results/evaluation_vggface2_arcface_detail.csv
```

> **Licença e privacidade:** não versionar nem redistribuir imagens ou anotações de identidade; as pastas padrão `data/celeba/`, `data/celeba_hq/`, `data/vggface2/`, `data/facescrub/` e `data/generic/` (inclusive `data/*/raw/`) estão no `.gitignore`. Cite Liu et al. 2015 (CelebA) e Cao et al. 2018 (CelebA-HQ). As identidades do CelebA só são obtidas mediante solicitação aos autores; o link antigo do zip retorna 404 e o oficial (Google Drive/Baidu) pode exigir confirmação. VGGFace2 é para uso acadêmico/não comercial: há divergência de termos entre o arXiv e o site da VGG, portanto **não** afirme CC BY 4.0 para os arquivos (links oficiais indisponíveis).

**FaceScrub** (`--dataset facescrub`): pastas `<raw>/actors/` e `<raw>/actresses/` com anotações `<raw>/actors_users_normal_bbox.txt` e `<raw>/actresses_users_normal_bbox.txt`. Aceita o TSV oficial de 6 colunas (`nome<TAB>image_id<TAB>face_id<TAB>url<TAB>(x1,y1,x2,y2)<TAB>sha256`, identidade `<actor_|actress_><nome_com_underscores>`, imagens em `<nome_com_underscores>/` ou `faces/`) e a convenção legada por espaços (`<nome> <id> <url> <x> <y> <w> <h>`, id `nm...` -> `actor_<id>`/`actress_<id>`). Somente basename da URL é usado para localizar arquivos, nunca a URL como caminho. Use `--min-images` baixo: das ~106k imagens, muitas identidades têm poucas fotos e seriam descartadas. Somente arquivos locais do usuário, sem download nem redistribuição; licença **CC BY-NC-ND 3.0** conforme o site oficial (Ng & Deng, 2014; o site exige formulário para senha de acesso), uso restrito à pesquisa.

```powershell
python -m src.main prepare-dataset --dataset facescrub --raw-dir <pasta-local-do-facescrub> --root data/facescrub --min-images 2 --seed 42
python -m src.main evaluate --splits data/facescrub/splits.json --model arcface --metrics-csv results/metrics.csv --output-json results/evaluation_facescrub_arcface.json --output-detail-csv results/evaluation_facescrub_arcface_detail.csv
```

### O que fica fora (e por quê)

"Todos os datasets famosos" não é atingível localmente neste projeto. Fora do `prepare-dataset`:
- **RFW**: protocolo 1:1 de fairness (4 grupos, 10 splits). Forçar `build_splits` criaria uma galeria 1:N artificial e risco de leak; pertence à auditoria de fairness, não ao pipeline 1:N.
- **IJB-A/B/C, IJB-S, TinyFace, WebFace260M**: disponibilidade/protocolo ou escala incompatível com execução local (IJB foi descontinuado pelo NIST em 14/03/2023; TinyFace/WebFace260M exigem acesso e recursos fora do escopo).
- **MegaFace**: descomissionado.
- **NIST FRTE**: somente submissão, não distribuição local.
- **YTF**: dataset de vídeo, não de imagens estáticas.

Fontes oficiais/levantadas: [Deep Face Recognition Survey (arXiv:1804.06655, Tab. XII)](https://arxiv.org/abs/1804.06655), [A Survey of Face Recognition (arXiv:2212.13038, Tab. 2)](https://arxiv.org/abs/2212.13038), [face-benchmark.org](https://face-benchmark.org/) e páginas oficiais dos datasets (LFW, InsightFace Dataset Zoo, CelebA, CelebA-HQ, VGG, FaceScrub, NIST).

## 9) Checklist de fechamento do ciclo
- [ ] Datasets listados e permissão de download registrada.
- [ ] `verify` rodado para arcface e auraface nos `.bin` disponíveis (resultados em `results/verification/<modelo>/`).
- [ ] `evaluate` 1:N rodado para arcface e auraface no LFW (métricas em `results/`).
- [ ] Galeria de famosos testada (LFW ou `data/gallery_famosos/`) para os dois modelos.
- [ ] Guia validado (comandos executam e caminhos de resultado conferem).
