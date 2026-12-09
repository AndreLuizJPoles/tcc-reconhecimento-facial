# Reconhecimento facial com ArcFace

Pipeline de **ArcFace** para o TCC: cadastro 1:N, dataset LFW, avaliação e um adaptador leve em cima do `buffalo_l` congelado. CosFace e AuraFace existem só como placeholder na factory; a implementação real nesta etapa é ArcFace.

Hardware de referência do grupo: Ryzen 5700G + RTX 4060 (o adaptador usa CUDA se estiver disponível, senão CPU).

## O que é ArcFace

ArcFace (Additive Angular Margin Loss) mapeia cada rosto para um vetor numa hiperesfera e separa identidades pelo ângulo. Artigo: [ArcFace (CVPR 2019)](https://openaccess.thecvf.com/content_CVPR_2019/html/Deng_J_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.html).

Neste projeto o backbone já vem treinado (`buffalo_l` / InsightFace). Nós não retreinamos o iResNet: o ONNX fica congelado.

## ROI, detecção e embedding

Fluxo por imagem:

1. Detector do InsightFace acha a face (bbox = ROI)
2. Alinhamento pelos landmarks
3. Embedding ArcFace 512-D, normalizado em L2

Cadastro, identificação e avaliação usam sempre essa face alinhada, não a foto inteira “crua”.

## Interface multi-modelo

`FaceEmbedder` é o contrato comum. `extract(image)` detecta, alinha e embute. `embed_aligned(images)` embute faces que **já chegaram alinhadas** (benchmarks `.bin`, sem detector): entrada `uint8` BGR, saída `(N, D)` com L2, e `flip=True` faz `normalize(f(x) + f(flip(x)))`. A factory `get_embedder(--model, --adapter)` devolve:

| Modelo | Status |
|--------|--------|
| `arcface` | Implementado (`buffalo_l`) |
| `arcface` + `--adapter caminho.pt` | ArcFace + `LinearAdapter` |
| `cosface` / `auraface` | Stub (`NotImplementedError`) |

`enroll` e `identify` aceitam `--model` e `--adapter` e continuam funcionando com galeria local.

## Adaptador leve

O `buffalo_l` é ONNX: não dá para fazer fine-tuning completo do backbone aqui. Em vez disso:

1. Extrai embeddings congelados no split de treino do LFW
2. Treina `LinearAdapter` (linear 512→512 + L2) com **cross-entropy** nas identidades
3. Na inferência, o mesmo detector/alinhamento roda e o vetor passa pela projeção

Checkpoint padrão: `results/adapters/arcface_linear.pt` (gitignored). O backbone já é ArcFace; o adaptador só especializa o espaço ao subconjunto LFW de treino.

## Dataset LFW

Usamos o [LFW](http://vis-www.cs.umass.edu/lfw/) (Labeled Faces in the Wild) para avaliação acadêmica. As imagens **não** entram no Git.

`prepare-lfw` baixa o LFW (primeiro pelo mirror Figshare do scikit-learn; o site da UMass costuma falhar em DNS), monta `data/lfw/raw/`, gera `data/lfw/splits.json` (train/val/test sem leak de identidade) e um layout `gallery/` + `query/` do split de teste. Identidades com poucas fotos entram como open-set (só query).

Se o download automático falhar:

```bash
# Baixe https://ndownloader.figshare.com/files/5976018 e salve como data/lfw/lfw.tgz
python -m src.main prepare-lfw
# ou
python -m src.main prepare-lfw --archive caminho/lfw.tgz
```

Licença/uso: o LFW é distribuição acadêmica de faces publicamente disponíveis; use só para pesquisa e não versione o dataset.

## Instalação

Python 3.10+. No diretório do projeto:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Dependências principais: InsightFace, ONNX Runtime, OpenCV, NumPy, Matplotlib, PyTorch, scikit-learn, tqdm, Pytest. GPU é opcional (CUDA do PyTorch na máquina com RTX 4060).

## Galeria local (enroll / identify)

```text
data/gallery/joao/foto1.jpg
data/gallery/maria/foto1.jpg
```

```bash
python -m src.main enroll --gallery data/gallery --output results/gallery.npz
python -m src.main identify --image caminho/consulta.jpg --index results/gallery.npz
```

Com modelo/adaptador:

```bash
python -m src.main enroll --model arcface --adapter none --gallery data/gallery
python -m src.main identify --model arcface --adapter results/adapters/arcface_linear.pt --image consulta.jpg --index results/gallery.npz
```

Equivalente: `python main.py ...`.

## LFW, treino do adaptador e avaliação

```bash
python -m src.main prepare-lfw
python -m src.main train-adapter --device cuda
python -m src.main evaluate --model arcface --adapter none
python -m src.main evaluate --model arcface --adapter results/adapters/arcface_linear.pt
```

O `evaluate` calibra o threshold na **validação** (maximiza F1) e fixa esse valor no **teste**. Saídas (sem embeddings):

- `results/metrics.csv` (resumo acumulado baseline vs adapter)
- `results/evaluation_summary.json`
- `results/evaluation_detail.csv` (por query)

Métricas: identification rate, closed-set accuracy, open-set rejection, rank-1, precision/recall/F1, matriz TP/FP/TN/FN, latência média de extract e de identify 1:N.

Se a máquina não tiver rede no CI, `prepare-lfw` não roda lá: os testes unitários usam pastas temporárias e mocks, sem baixar LFW nem `buffalo_l`.

## Verificação 1:1 (LFW, CFP-FP, AgeDB-30, CALFW, CPLFW)

Além da identificação 1:N, o pipeline roda o protocolo padrão de verificação dos `.bin` do InsightFace: pares já alinhados em 112×112. O detector não entra — só `embed_aligned`.

São 10 folds **sem embaralhar** (a ordem do arquivo já é a dos folds oficiais). Em cada fold o limiar de cosseno é o que maximiza a acurácia nos outros 9; a acurácia sai no fold que ficou de fora. O resumo é média ± desvio-padrão. Também saem ROC/AUC, EER, TAR@FAR em 1e-2, 1e-3 e 1e-4, e o melhor limiar.

### De onde vêm os `.bin`

Não é o `lfw.tgz` da UMass. Os arquivos `lfw.bin`, `cfp_fp.bin`, `agedb_30.bin`, `calfw.bin` e `cplfw.bin` acompanham os pacotes de treino do [Dataset Zoo do InsightFace](https://github.com/deepinsight/insightface/blob/master/recognition/_datasets_/README.md):

- **MS1M-ArcFace** (pasta `faces_emore`) traz os cinco, mais `cfp_ff.bin` e `vgg2_fp.bin`. [Google Drive](https://drive.google.com/file/d/1SXS4-Am3bsKSK615qbYdbA_FMVh3sAvR/view?usp=sharing), [Baidu](https://pan.baidu.com/s/1S6LJZGdqcZRle1vlcMzHOQ).
- **MS1M-RetinaFace** traz o mesmo estilo de validação (`lfw.bin`, `cfp_fp.bin`, `agedb_30.bin`, `cfp_ff.bin`). [Google Drive](https://drive.google.com/file/d/1JgmzL9OLTqDAZE86pBgETtSQL4USKTFy/view?usp=sharing), [Baidu](https://pan.baidu.com/s/1RBnaW88PC6cKqtYwgfVX8Q) (código `8eb3`). CALFW e CPLFW estão no pacote `faces_emore`.

O `train.rec` é grande e não entra no Git. O script abaixo só copia os `.bin`:

```bash
python scripts/prepare_verification.py --archive caminho/faces_emore.zip --benchmarks lfw cfp_fp agedb_30 calfw cplfw
```

Também aceita a pasta já extraída no lugar do zip. Atalho, se não quiser baixar o pacote inteiro: um espelho comunitário só dos `.bin` (mesmo pickle; não é o zoo oficial):

```bash
python scripts/prepare_verification.py --benchmarks lfw cfp_fp agedb_30 calfw cplfw
# equivalente:
python -m src.main prepare-verification --benchmarks lfw
```

Os arquivos vão para `data/verification/` (gitignored). Se o espelho falhar, baixe o pacote oficial e use `--archive`, ou copie os `.bin` na mão e rode com `--source local`.

### Rodar o ArcFace

```bash
python -m src.main verify --model arcface --benchmarks lfw cfp_fp agedb_30 calfw cplfw --device cpu
python -m src.main verify --model arcface --benchmarks lfw --device cpu --flip --roc
```

`--device cuda` usa a GPU do ONNX (`ctx_id=0`; precisa de `onnxruntime-gpu`). `--flip` é o protocolo com que o InsightFace publica a tabela do `buffalo_l`: LFW 99,83%, CFP-FP 99,33%, AgeDB-30 98,23% ([model zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md)). CALFW e CPLFW não estão nessa tabela.

Saídas em `results/verification/<modelo>/`. O nome do modelo separa as rodadas, então `results/verification/arcface/cfp_fp.json` não é sobrescrito por outro extrator. Uma nova rodada do mesmo modelo e da mesma base regrava o JSON e o CSV daquela base. Com `--roc`, a curva também é regravada (`<base>_roc.json` e `<base>_roc.png`).

O `summary.csv` / `summary.json` não fica só com os benchmarks da execução atual. Depois de gravar os arquivos da rodada, o resumo é remontado a partir dos JSON por base que já estão na pasta do modelo, na ordem lfw, cfp_fp, agedb_30, calfw, cplfw. Rodar só o LFW deixa as outras bases no resumo.

Entram no Git: esses JSON, CSV e PNG. Continuam de fora: os `.bin` em `data/verification/`, embeddings (`*.npy`, `*.npz`), `results/gallery.npz`, `results/adapters/**` e imagens pessoais.

Acurácia no JSON é fração (0,9983 = 99,83%). O limiar é cosseno, não a distância L2 do código MXNet.

### Para plugar AuraFace ou AdaFace

O `verify` não chama `extract`. O modelo novo precisa implementar `embed_aligned(images, *, flip=False, batch_size=32)`:

1. Receber `uint8` BGR, HWC ou NHWC, já alinhado em 112×112 (quem espera RGB converte aqui).
2. Devolver `float32` `(N, D)` com norma L2 = 1.
3. Com `flip=True`, somar a saída **crua** da rede na imagem e no espelho horizontal e normalizar só no final.

O nome do extrator entra na factory (`get_embedder`) e o comando continua `--model <nome> --benchmarks ...`.

## Como testar

```bash
pip install -r requirements.txt
pytest
```

Cobertura: factory/protocolo, adaptador 512→512 + L2, métricas 1:N e verificação 10-fold sintéticas, loader de `.bin` sintético, prepare dos benchmarks via zip local, train/evaluate com extractor mockado, enroll/identify. Os testes não baixam LFW nem `buffalo_l`.

## Limitações

- Só ArcFace implementa `extract` e `embed_aligned`; CosFace/AuraFace/AdaFace ficam para o grupo (o contrato está em `FaceEmbedder`)
- Adaptador leve, não treino full iresnet50
- LFW em pastas e os `.bin` de verificação precisam de download local (não versionados)
- Os números do model zoo do `buffalo_l` usam `--flip`; sem a flag a acurácia costuma ficar um pouco abaixo
- Threshold do `identify` manual continua podendo ser passado na mão; no `evaluate` ele vem da val
- Qualidade depende da detecção/alinhamento do `buffalo_l`
- Índice `results/gallery.npz`, embeddings e checkpoints do adaptador não devem ir para o GitHub. Os JSON, CSV e PNG de `results/verification/<modelo>/` entram no Git e são regravados a cada rodada daquele modelo

## Referências

- Deng, J., Guo, J., Xue, N., & Zafeiriou, S. (2019). ArcFace: Additive Angular Margin Loss for Deep Face Recognition. *CVPR*.
- InsightFace: https://github.com/deepinsight/insightface
- Dataset Zoo (`.bin` de LFW, CFP-FP, AgeDB-30, CALFW, CPLFW): https://github.com/deepinsight/insightface/blob/master/recognition/_datasets_/README.md
- LFW: http://vis-www.cs.umass.edu/lfw/
