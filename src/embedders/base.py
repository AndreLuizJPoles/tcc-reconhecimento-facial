"""Protocolo comum de extrator facial (detecta ROI, alinha e embute)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from src.models import FaceDetection


@runtime_checkable
class FaceEmbedder(Protocol):
    """Extrai faces alinhadas (ROI) e embeddings L2-normalizados.

    Dois caminhos:

    - ``extract``: detectar bbox (ROI) -> alinhar -> embedding. No ArcFace
      isso ocorre dentro do pipeline buffalo_l (SCRFD + alinhamento).
    - ``embed_aligned``: a face **já veio alinhada** (benchmarks InsightFace
      ``.bin``, 112x112). Não roda detector. AuraFace e AdaFace precisam
      implementar os dois métodos para entrar na mesma avaliação.
    """

    name: str

    def extract(self, image: np.ndarray) -> list[FaceDetection]:
        """Detecta rostos na imagem e devolve embeddings por face."""
        ...

    def embed_aligned(
        self,
        images: np.ndarray | Sequence[np.ndarray],
        *,
        flip: bool = False,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Embeddings de faces já alinhadas, sem detecção.

        Contrato (independente do backbone):

        - ``images``: ``uint8`` BGR no layout do OpenCV. Um HWC, uma lista de
          HWC, ou um batch NHWC. No ArcFace cada face é 112x112 (o loader dos
          ``.bin`` já entrega esse tamanho). Quem espera RGB converte
          **dentro** da implementação.
        - Retorno: ``float32`` de shape ``(N, D)``, cada linha com norma L2 = 1.
        - ``flip=True``: soma a saída crua da rede na imagem e no espelhamento
          horizontal e só então normaliza em L2 (protocolo de teste do
          InsightFace: ``normalize(f(x) + f(flip(x)))``).
        - ``batch_size``: tamanho do lote interno. Não muda o resultado.
        """
        ...
