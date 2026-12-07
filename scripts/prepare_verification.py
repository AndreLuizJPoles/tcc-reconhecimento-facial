"""Baixa ou extrai os .bin de verificação 1:1 (LFW, CFP-FP, AgeDB-30, CALFW, CPLFW).

Equivalente a ``python -m src.main prepare-verification``. Cross-platform:
é Python, não um .bat.

Exemplos:
    python scripts/prepare_verification.py --benchmarks lfw
    python scripts/prepare_verification.py --archive caminho/faces_emore.zip
    python scripts/prepare_verification.py --source local
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


if __name__ == "__main__":
    from src.main import main

    sys.argv = [sys.argv[0], "prepare-verification", *sys.argv[1:]]
    main()
