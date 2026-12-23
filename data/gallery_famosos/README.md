# Galeria de famosos (testes)

Estrutura (1 subpasta por identidade, 1+ fotos por pessoa):

- data/gallery_famosos/
  - Nome_Sobrenome/
    - foto1.jpg
    - foto2.jpg

Uso:
- Enroll: python -m src.main enroll --gallery data/gallery_famosos --output results/gallery_famosos_<modelo>.npz --model arcface
- Identify: python -m src.main identify --image <foto_teste.jpg> --index results/gallery_famosos_<modelo>.npz --model arcface --output-json results/identification.json --output-figure results/identification.png

Observacoes:
- Use o MESMO --model no enroll e no identify (nao misture modelos/indices).
- LFW (prepare-lfw) tambem gera galeria com nomes de celebridades em data/lfw/gallery (apos download autorizado).
- Nao inclua imagens sem direito de uso.

