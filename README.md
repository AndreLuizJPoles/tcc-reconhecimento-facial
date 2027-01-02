# Reconhecimento facial com ArcFace e AuraFace

Pipeline de reconhecimento facial para o TCC: cadastro 1:N, dataset LFW, avaliação e um adaptador leve em cima do `buffalo_l` congelado. Dois modelos são implementados e escolhidos por `--model`:

- **`arcface`** (padrão): InsightFace `buffalo_l` (SCRFD + ArcFace, 512-D).
- **`auraface`**: AuraFace-v1 `glintr100.onnx` + detector YuNet do OpenCV, 512-D.

CosFace continua como placeholder na factory. O adaptador linear existe só para ArcFace.

Hardware de referência do grupo: Ryzen 5700G + RTX 4060 (o adaptador usa CUDA se estiver disponível, senão CPU).

Visão geral do caminho dos dados em dois diagramas curtos: [Diagrama de fluxo do pipeline](docs/DIAGRAMA_FLUXO.md).

## O que é ArcFace

ArcFace (Additive Angular Margin Loss) mapeia cada rosto para um vetor numa hiperesfera e separa identidades pelo ângulo. Artigo: [ArcFace (CVPR 2019)](https://openaccess.thecvf.com/content_CVPR_2019/html/Deng_J_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.html).

Neste projeto o backbone já vem treinado (`buffalo_l` / InsightFace). Nós não retreinamos o iResNet: o ONNX fica congelado.

## ROI, detecção e embedding

Fluxo por imagem:

1. Detector do InsightFace acha a face (bbox = ROI)
2. Alinhamento pelos landmarks
3. Embedding ArcFace 512-D, normalizado em L2

Cadastro, identificação e avaliação usam sempre essa face alinhada, não a foto inteira “crua”. Se uma imagem tiver mais de uma face, o CLI exige `--face-index` explícito (não há seleção silenciosa). No AuraFace as detecções saem da maior para a menor área da bbox, então o índice 0 é o maior rosto; nas auditorias de fairness a escolha é `--multi-face-policy`, documentada em `tests/fairness_audit/README.MD`.

## Interface multi-modelo

`FaceEmbedder` é o contrato comum. `extract(image)` detecta, alinha e embute. `embed_aligned(images)` embute faces que **já chegaram alinhadas** (benchmarks `.bin`, sem detector): entrada `uint8` BGR, saída `(N, D)` com L2, e `flip=True` faz `normalize(f(x) + f(flip(x)))`. A factory `get_embedder(--model, --adapter)` devolve:

| Modelo | Status |
|--------|--------|
| `arcface` | Implementado (`buffalo_l`) |
| `arcface` + `--adapter caminho.pt` | ArcFace + `LinearAdapter` |
| `auraface` | Implementado (`glintr100.onnx` + YuNet) |
| `cosface` | Stub (`NotImplementedError`) |

`enroll` e `identify` aceitam `--model` e `--adapter` e continuam funcionando com galeria local. Modelo desconhecido gera `ValueError` com a lista de suportados; `--adapter` com `auraface` gera erro explícito (adaptador só existe para ArcFace).

### AuraFace: pesos e diferenças

O código fica em `src/embedders/auraface.py` (`src/models_auraface.py` reexporta por compatibilidade). Os dois ONNX vão para `Models/` (gitignored):

```bash
download_auraFace_weights.bat   # Windows
download_auraFace_weights.sh  # Linux/macOS
```

Os scripts baixam `glintr100.onnx` (Hugging Face `fal/AuraFace-v1`) e `face_detection_yunet_2023mar.onnx` (OpenCV Zoo) com `curl -fL`, removem arquivo incompleto e saem com erro se algum download falhar. Sem o `glintr100.onnx`, a factory lança `FileNotFoundError`; o YuNet só é exigido no primeiro `extract` (o `verify` 1:1 usa apenas `embed_aligned`).

Fluxo: YuNet roda em múltiplas escalas (lado maior 640 e original limitado a 1280; escalas que ampliariam a imagem são puladas) → bbox e 5 landmarks voltam para a imagem original → NMS (IoU 0.4) funde duplicatas → faces ordenadas da maior para a menor área → 5 landmarks são **reordenados** (o menor x vira o primeiro olho e o primeiro canto da boca) e alinhados ao template ArcFace na imagem original → recorte 112×112 → ONNX espera RGB em `(x - 127.5) / 127.5`, NCHW → embedding L2. O limiar padrão do `extract` é `0.8`, o mesmo do gerador de galeria. A bbox do YuNet (`[x, y, w, h]`) é convertida no extrator para `[x1, y1, x2, y2]`, que é o contrato de `FaceDetection.bbox` usado pelo desenho e pela galeria. Observação: o `glintr100.onnx` declara saída com batch 1; `embed_aligned` em lote funciona, mas o ONNX Runtime emite um aviso de shape inference.

### Licenças e o que não misturar

- **AuraFace-v1** (`glintr100.onnx`): Apache-2.0 (fal.ai); **YuNet**: MIT (OpenCV Zoo).
- **InsightFace / `buffalo_l`**: pacote voltado a pesquisa, com termos de uso não comercial — confira a licença antes de qualquer uso além do acadêmico. Nesta máquina o modelo (~344 MB) já foi baixado com autorização para `~/.insightface/models/buffalo_l` e validado em CPU (`cpu (CPUExecutionProvider)`) e GPU (`cuda (CUDAExecutionProvider, CPUExecutionProvider)`), com embeddings `(2, 512)` normalizados; datasets e demais pesos seguem sem download sem pedido explícito.
- ArcFace e AuraFace produzem embeddings 512-D normalizados em L2, mas em **espaços diferentes** (treino e detector distintos). Não compare vetor de um modelo com galeria do outro, nem some detectores.
- Scores de similaridade não são comparáveis entre modelos: o threshold precisa ser calibrado por modelo. O padrão do código (`DEFAULT_THRESHOLD`, `src/evaluation.py:13`) é `0.5`; o valor `0.45` usado na documentação do AuraFace e nos scripts de fairness 1:N é provisório e não calibrado, e não deve ser aplicado ao ArcFace sem calibração própria.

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

Para outros datasets 1:N, o comando simples com auto-download é `python -m src.main prepare-dataset --dataset lfw`, seguido de `python -m src.main evaluate --splits data/lfw/splits.json --model arcface`. Os `.bin` 1:1 (`lfw`, `cfp_fp`, `agedb_30`, `calfw`, `cplfw`) usam `prepare-verification` + `verify`. CelebA, CelebA-HQ, VGGFace2, FaceScrub e `generic` exigem download manual e `prepare-dataset --dataset <nome> --raw-dir <pasta local>` por licença/registro, sem download automático nem redistribuição (o LFW é o único com download automático em `prepare-dataset`). Saídas padrão em `data/<nome>/` ficam fora do Git. Detalhes, formatos, exclusões e avisos de licença em [docs/GUIA_TESTES_DATASETS.md](docs/GUIA_TESTES_DATASETS.md) (seção 8).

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
# AuraFace (YuNet + glintr100)
python -m src.main enroll --model auraface --gallery data/gallery --output results/gallery_auraface.npz
python -m src.main identify --model auraface --image consulta.jpg --index results/gallery_auraface.npz
```

Use índices separados por modelo (`gallery.npz` x `gallery_auraface.npz`): os embeddings de ArcFace e AuraFace não podem ser comparados entre si. Threshold padrão do `identify` é `0.5`; para AuraFace o valor provisório sugerido é `0.45`, sempre a recalibrar na validação.

Recortes 112×112 gerados pelo `gallery` já estão alinhados: o `enroll` embute com `embed_aligned`, sem detectar de novo.

Equivalente: `python main.py ...`.

## Gerador de galeria facial (interface Desktop)

Ferramenta **local de organização** para montar a galeria 1:N a partir de uma pasta de fotos, com interface Desktop visual e interativa. **100% offline**: usa apenas o detector YuNet local (`Models/face_detection_yunet_2023mar.onnx`, MIT), sem baixar datasets, imagens ou pesos, e sem campos demográficos (somente o nome da pessoa).

**Não conforme** à ISO/IEC 19795-6:2012 nem à ISO/IEC 19795-10:2024; **não é** relatório público de impacto nem avaliação de fairness. Serve só para revisar detecções e organizar recortes por identidade.

```bash
python -m src.main gallery --input diretorio_de_exemplo/all --output data/gallery
```

Cada foto aparece com os retângulos dos rostos detectados e a etiqueta `#N` (`#1..#9`, ordenados por `det_score` decrescente). O fluxo é de **associação por identidade**: nada é salvo automaticamente na detecção. Os recortes associados só são gravados após confirmação humana em **Confirmar identidade** / **Salvar edição** (no modo edição) ou `Enter`, que tem exatamente o mesmo comportamento desses botões. `det_score` mede a confiança da detecção, nunca é prova de identidade.

- **Layout, tema e logs:** tema escuro e **sem scroll vertical na interface**; a imagem se ajusta ao espaço disponível sem quebrar o layout. Os **Logs do processamento** começam recolhidos atrás de uma seta (`▸`/`▾`), e a barra de ações (**Ignorar**, **Confirmar identidade**/**Salvar edição**) permanece visível.
- **Selecionar Diretório e menu da imagem:** o botão **Selecionar Diretório** aparece tanto na área da imagem detectada quanto em **Atribuídos** (substituindo **Abrir pasta** e **Editar**), exibindo o caminho atual abreviado por elipses. Ele troca a pasta de imagens monitorada pelo watcher **sem fechar a janela**. O botão direito na imagem continua oferecendo ver no diretório, trocar diretório de imagens, tela cheia e enquadramento.
- **Enquadramento e tela cheia:** `F11` (ou o botão **Tela cheia (F11)**) abre a tela cheia, com `Esc` saindo mesmo em fullscreen. **Duplo clique fora de um rosto detectado** ativa a edição do enquadramento (arraste para mover, roda do mouse ou `+`/`-` para ampliar/reduzir, **Ajustar** ou `Ctrl+0` para restaurar).
- **Photo Stack e preview:** o **Photo Stack é sempre visível** (não abre ao passar o mouse), em **grade compacta**, com o **preview do recorte alinhado 112×112 à direita** e seus dados (`rank`, `det_score`, `bbox` e associações).
- **Associação por identidade:** selecione a identidade (clique ou `↑`/`↓`) e pressione `1..9` **da linha superior do teclado** (não do numpad) para associar o crop `#N` daquela imagem à identidade selecionada. Repita com outro número para associar mais crops à mesma identidade (máximo = número de crops da imagem). Também é possível clicar num crop na foto/Photo Stack para associá-lo à identidade já selecionada, ou selecionar crop(s) e clicar em outra identidade para associá-lo nela — assim dá para distribuir rostos diferentes da mesma foto entre identidades distintas. Badges `#N` (atribuído) e `+N` (associado/pendente) aparecem ao lado de cada identidade e no grafo; **clicar no badge remove o crop daquela identidade**.
- **Remoção (`DEL` e botão direito na identidade):** `DEL` remove o(s) crop(s) selecionado(s) da identidade; se a identidade ficar sem nenhum crop associado/atribuído, pergunta se deseja excluí-la. O botão direito na identidade oferece **Remover todos associados** (só pendentes), **Remover todos crops associados e atribuídos** e **Remover identidade** (quando não há crops).
- **Seleção para inspeção, Ignorar e navegação:** `Shift+1..9` soma à seleção para inspeção (sem associar). `Espaço` (fora dos campos de texto) ou o botão **Ignorar** ignora **somente o(s) rosto(s) selecionado(s)**, inclusive no modo edição, **mantendo a agregação**. `↑`/`↓` trocam a identidade; `←`/`→` trocam de imagem; digitar na busca filtra identidades existentes.
- **Nova identidade em um campo:** basta digitar `thiago souza` (ou quantos sobrenomes for preciso, como `maria das neves de souza e silva`); espaços repetidos viram `_` e tudo vai em TitleCase (`Maria_Das_Neves_De_Souza_E_Silva`), sem limite de tokens nem de caracteres. **Criar identidade** já a mostra na lista de identidades, sem gravar nenhum crop.
- **Observação contínua e Finalizar:** o watcher observa a pasta de imagens continuamente e inclui fotos novas na fila sem reabrir a janela; também **remove da fila e dos contadores as imagens apagadas da pasta**, corrigindo contagens inconsistentes (como `2/2`). Ao chegar a 100% das imagens revisadas, o botão **Finalizar** aparece, conclui a sessão e fecha a interface; se surgirem novas fotos, o progresso volta a ficar pendente.
- **Atribuídos em grafo, edição e Desagregar:** as associações aparecem em árvore por identidade (também com os badges `#N`/`+N`), com busca por nome de identidade ou arquivo. Clicar no checkbox ou no nome do grupo marca/desmarca os filhos, e **Selecionar todos** atua sobre os grupos da busca atual. **Editar selecionados** e **Desagregar** ficam **lado a lado**: **Editar selecionados** carrega os itens no fluxo de revisão com faixa `EDITANDO` e marcação nos rostos, e **Salvar edição** (ou `Enter`) grava os recortes associados preservando o histórico (`edit_of`, `moved_to`) e bloqueando colisões e SHA duplicado. **Desagregar** remove o vínculo e **devolve a imagem à fila de imagens a resolver como novo item**.
- **Saída por identidade:** recortes alinhados 112×112 BGR salvos como JPEG em `<output>/<Identidade>/<Identidade>_0001.jpg`, uma face por arquivo (exigência do `FaceGallery.enroll`). Nenhum arquivo é sobrescrito; colisões de nome normalizado ou SHA-256 duplicado entre identidades são bloqueadas com aviso claro.
- **Retomada e rastreabilidade:** `gallery_manifest.json` registra o status de cada imagem (`detected`, `no_face`, `error`, `assigned`, `ignored`), `ignored_faces` por imagem e cada confirmação com `source_path`, `face_index`, `sha256`, `identity`, `timestamp`, `confirmed_by`, hash dos pesos YuNet, `bbox`, `det_score` e motivo de skip. Uma nova execução pula o que já foi processado; `gallery_builder.log` e o painel de logs recolhível guardam erros e fotos sem rosto com timestamp.
- **Opções úteis:**
  - `--headless`: roda a detecção sem abrir a janela (sem atribuição de identidades, que é manual).
  - `--score-threshold 0.8`: confiança mínima do YuNet para aceitar uma detecção.
  - `--det-size 640`, `--max-side 1280`: escalas da detecção YuNet (lado menor e teto do lado maior).
  - `--retry-errors`: reprocessa imagens marcadas como `error` no manifesto.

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

### Rodar ArcFace e AuraFace

```bash
python -m src.main verify --model arcface --benchmarks lfw cfp_fp agedb_30 calfw cplfw --device cpu
python -m src.main verify --model arcface --benchmarks lfw --device cpu --flip --roc
python -m src.main verify --model auraface --benchmarks lfw --device cpu --flip --roc
```

Os dois extratores implementam `embed_aligned`, então o mesmo `verify` roda com `--model arcface` ou `--model auraface` e grava em pastas separadas (`results/verification/arcface/` e `results/verification/auraface/`).

`--device cpu` fixa `CPUExecutionProvider` no AuraFace (nunca cai para CUDA); `--device cuda` pede `CUDAExecutionProvider` + CPU e falha com mensagem clara se o `onnxruntime-gpu` não estiver instalado. No ArcFace, o mesmo `--device` vira `ctx_id=-1/0`. O JSON/CSV de `verify` grava o **provider efetivo** carregado pela sessão (campo `device`, ex.: `cuda (CUDAExecutionProvider, CPUExecutionProvider)`), não apenas o pedido. `--flip` é o protocolo com que o InsightFace publica a tabela do `buffalo_l`: LFW 99,83%, CFP-FP 99,33%, AgeDB-30 98,23% ([model zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md)). CALFW e CPLFW não estão nessa tabela.

Saídas em `results/verification/<modelo>/`. O nome do modelo separa as rodadas, então `results/verification/arcface/cfp_fp.json` não é sobrescrito por outro extrator. Uma nova rodada do mesmo modelo e da mesma base regrava o JSON e o CSV daquela base. Com `--roc`, a curva também é regravada (`<base>_roc.json` e `<base>_roc.png`).

O `summary.csv` / `summary.json` não fica só com os benchmarks da execução atual. Depois de gravar os arquivos da rodada, o resumo é remontado a partir dos JSON por base que já estão na pasta do modelo, na ordem lfw, cfp_fp, agedb_30, calfw, cplfw. Rodar só o LFW deixa as outras bases no resumo.

Entram no Git: esses JSON, CSV e PNG. Continuam de fora: os `.bin` em `data/verification/`, embeddings (`*.npy`, `*.npz`), `results/gallery.npz`, `results/adapters/**` e imagens pessoais.

Acurácia no JSON é fração (0,9983 = 99,83%). O limiar é cosseno, não a distância L2 do código MXNet.

### Figuras comparativas

Depois de gravar `results/verification/<modelo>/` (com `--roc` para as curvas), o comando `plot-comparison` lê todas as pastas de modelo e gera as figuras do artigo. **CPU e GPU ficam separadas**: a saída padrão vai para `results/figures/cpu/` ou `results/figures/gpu/`, conforme o provider efetivo gravado nos JSON, e os resumos CSV/MD declaram o dispositivo. Rodadas de dispositivos diferentes nunca são misturadas no mesmo gráfico.

```bash
python -m src.main plot-comparison
python -m src.main plot-comparison --results-dir results/verification --output-dir results/figures/cpu --device-label cpu --dpi 300
python -m src.main plot-comparison --results-dir <pasta>/gpu_verification --output-dir results/figures/gpu --device-label gpu --dpi 300
```

Saídas em cada pasta `results/figures/<dispositivo>/`:

- `accuracy_by_benchmark.png` — acurácia 10-fold (%) com barras de desvio
- `roc_comparison.png` — ROC sobrepostas (FAR em escala log, 10⁻⁴ a 1). Pontos com FAR=0 ficam de fora do recorte; a AUC da legenda é a global da curva completa. A grade cresce com o número de benchmarks e reserva o último painel para a legenda.
- `tar_at_far_comparison.png` — TAR@FAR 10⁻³ e 10⁻⁴
- `eer_comparison.png` — EER (%)
- `comparison_summary.csv` e `comparison_summary.md` — tabela modelo × benchmark, com `device` / `**Dispositivo:** CPU|GPU`

As figuras comparativas seguem o RICT Facens (NBR 6022): PNG 300 DPI, fundo branco, rótulos em português e **sem título geral** (número e título ficam no texto). Rótulos de subpainel, como o nome do benchmark, permanecem. Os eixos de acurácia e TAR@FAR usam recorte para ler diferenças pequenas e trazem a marca `Eixo cortado`. Os `_roc.png` individuais em `results/verification/<modelo>/` continuam a 120 DPI.

Os números versionados são reprodução local do protocolo InsightFace 10-fold com `--flip`, em CPU, a partir dos `.bin` de verificação (espelho comunitário ou pacote do Dataset Zoo). Não há medição de eficiência no mesmo hardware neste recorte. `TAR@FAR=10⁻³` é o ponto mais estável; `TAR@FAR=10⁻⁴` é indicativo, porque o limiar sai do quantil de cerca de 2.700 impostores por fold. A acurácia média do gráfico de eficiência, quando houver arquivo, é média simples dos benchmarks, sem ponderar por `n_pairs`. Licenças: `buffalo_l` e os `.bin` são de pesquisa não comercial; AuraFace-v1 é Apache-2.0.

`--efficiency-file` (CSV/JSON com latência ou vazão no mesmo hardware) gera também `quality_vs_efficiency.png`. Sem esse arquivo o gráfico de eficiência é omitido: o tempo de parede da verificação em CPU não entra como métrica oficial.

Os conjuntos versionados em `results/figures/cpu/` (PR 6, CPU) e `results/figures/gpu/` (reprodução independente em CUDA) concordam dentro do arredondamento float: Δacurácia máx. 0,0167 pp (CALFW), ΔAUC máx. 0,0000024, ΔEER e ΔTAR@FAR 0,00 pp. Detalhes e comandos de regeneração em `results/figures/README.md`.

### Para plugar AdaFace (ou outro modelo)

O `verify` não chama `extract`. O modelo novo precisa implementar `embed_aligned(images, *, flip=False, batch_size=32)`:

1. Receber `uint8` BGR, HWC ou NHWC, já alinhado em 112×112 (quem espera RGB converte aqui).
2. Devolver `float32` `(N, D)` com norma L2 = 1.
3. Com `flip=True`, somar a saída **crua** da rede na imagem e no espelho horizontal e normalizar só no final.

O nome do extrator entra na factory (`get_embedder`) e o comando continua `--model <nome> --benchmarks ...`.

## Execução em GPU (opcional)

Use um ambiente separado para GPU. Não instale `onnxruntime` e `onnxruntime-gpu` no mesmo ambiente: os dois pacotes conflitam. O projeto fornece `requirements-gpu.txt` com `onnxruntime-gpu[cuda,cudnn]==1.32.0` ([PyPI](https://pypi.org/project/onnxruntime-gpu/1.32.0/)):

```powershell
python -m venv .venv-gpu
$env:PIP_NO_DEPS='1'
.\.venv-gpu\Scripts\python -m pip install --no-cache-dir -r requirements-gpu.txt
```

`PIP_NO_DEPS=1` é obrigatório: `requirements-gpu.txt` é uma lista congelada e, sem isso, o `insightface` puxa o `onnxruntime` CPU e sobrescreve o módulo GPU.

Requisitos oficiais do ONNX Runtime GPU: `onnxruntime-gpu` 1.32.0 é build **CUDA 13.0 / cuDNN 9** e exige driver CUDA **13.0 ou newer**; desde a versão 1.27 o pacote padrão do PyPI já vem com CUDA 13.0 ([requisitos do provider CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)). O driver desta máquina reporta CUDA 13.4, portanto atende. O extras `[cuda,cudnn]` instala as DLLs NVIDIA via pip, sem toolkit separado ([guia de instalação](https://onnxruntime.ai/docs/install/)). Para CUDA 12.x é preciso um build/pacote separado, com CUDA 12.8 ou superior.

Para verificação 1:1, `--device` aceita `cpu` ou `cuda` e funciona para os dois modelos:

```bash
python -m src.main verify --model arcface --device cuda --benchmarks lfw --data-dir data/verification
python -m src.main verify --model auraface --device cuda --benchmarks lfw --data-dir data/verification
```

Na avaliação 1:N (`evaluate`), `--device` aceita `cpu`, `cuda` ou `auto` (padrão: usa GPU se disponível) para os dois modelos; `--ctx-id` permanece como opção legada do InsightFace. O relatório registra o **provider efetivo** (por exemplo, `CUDAExecutionProvider`), e não apenas o valor pedido: confira esse campo para saber se a GPU foi realmente usada.

`torch` no `requirements-gpu.txt` é opcional e serve somente ao fine-tuning do adaptador (`src/finetuning.py`); inferência com ArcFace/AuraFace não precisa de torch. Para treinar o adaptador em GPU, use o índice PyTorch com CUDA 13 conforme comentário no próprio `requirements-gpu.txt`.

## Como testar

```bash
pip install -r requirements.txt
pytest
```

Cobertura: factory/protocolo (incluindo `auraface`), extrator AuraFace (bbox YuNet → xyxy, ordenação de landmarks, pré-processamento RGB/NCHW, `embed_aligned` com flip), desenho da bbox, adaptador 512→512 + L2, métricas 1:N e verificação 10-fold sintéticas, loader de `.bin` sintético, prepare dos benchmarks via zip local, train/evaluate com extractor mockado, enroll/identify, figuras comparativas (`plot-comparison`). Os testes não baixam LFW, `buffalo_l` nem os ONNX do AuraFace (são mockados); `torch` é necessário só para os testes do adaptador.

Testes end-to-end do gerador de galeria:
- `tests/test_gallery_ui_e2e.py`: aciona a interface Tkinter real com eventos de teclado/mouse e `GalleryJob` real (detecção determinística mockada), 100% offline; cobre atalhos `1..9`, `Espaço`/`Enter` por rosto, stack sem `IndexError`, identidades longas e seleção do grafo (pai colapsado, busca e persistência).
- `tests/test_e2e_playwright.py`: usa Playwright sobre um harness HTTP **localhost** (`tests/gallery_e2e_harness.py`) ligado ao mesmo `GalleryJob`, sem rede externa. Para executá-lo, instale o cliente e o navegador de teste (`pip install playwright && playwright install chromium`); quando indisponíveis, o módulo é ignorado pelo `pytest`.

`tests/fairness_audit/` traz os scripts de auditoria de fairness: **avaliações tecnológicas/cenário de pares e galerias estáticas** que reutilizam conceitos da ISO/IEC 19795-6:2012 e da ISO/IEC 19795-10:2024, **não conformes** a nenhuma das duas normas (ver não conformidade, IC 95%, FMR intra/inter, resolução ~3/n, proveniência do rótulo e "o que NÃO afirmar" em `tests/fairness_audit/README.MD`); dependências extras em `tests/fairness_audit/requirements_fairness.txt` (pandas, seaborn).

## Limitações

- `arcface` e `auraface` implementam `extract` e `embed_aligned`; CosFace/AdaFace ficam para o grupo (o contrato está em `FaceEmbedder`)
- O adaptador linear só se aplica ao ArcFace; `--adapter` com `auraface` é rejeitado
- Os pesos do AuraFace (`Models/*.onnx`) precisam do `.bat` ou download manual
- O `glintr100.onnx` emite aviso do ONNX Runtime ao rodar `embed_aligned` com lote > 1 (a saída declarada é batch 1)
- Adaptador leve, não treino full iresnet50
- LFW em pastas e os `.bin` de verificação precisam de download local (não versionados)
- Os números do model zoo do `buffalo_l` usam `--flip`; sem a flag a acurácia costuma ficar um pouco abaixo
- Threshold do `identify` manual continua podendo ser passado na mão; no `evaluate` ele vem da val
- Qualidade depende da detecção/alinhamento de cada modelo (`buffalo_l` ou YuNet); elencar os dois no TCC separa o efeito do extrator
- Índice `results/gallery.npz`, embeddings e checkpoints do adaptador não devem ir para o GitHub. Os JSON, CSV e PNG de `results/verification/<modelo>/` entram no Git e são regravados a cada rodada daquele modelo. As figuras de `results/figures/` também entram no Git

## Referências

- Deng, J., Guo, J., Xue, N., & Zafeiriou, S. (2019). ArcFace: Additive Angular Margin Loss for Deep Face Recognition. *CVPR*.
- InsightFace: https://github.com/deepinsight/insightface
- Dataset Zoo (`.bin` de LFW, CFP-FP, AgeDB-30, CALFW, CPLFW): https://github.com/deepinsight/insightface/blob/master/recognition/_datasets_/README.md
- LFW: http://vis-www.cs.umass.edu/lfw/
