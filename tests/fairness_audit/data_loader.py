"""Carregamento de dados para auditoria de fairness."""

import pandas as pd
from pathlib import Path
from typing import List
import numpy as np


class DemographicDataset:
    """Dataset de imagens faciais com rótulos demográficos.

    Espera um CSV com colunas: image_path, identity, demographic_group.
    """

    def __init__(self, csv_path: str | Path, base_dir: str | Path | None = None):
        self.df = pd.read_csv(csv_path)
        required = {"image_path", "identity", "demographic_group"}
        if not required.issubset(self.df.columns):
            raise ValueError(f"CSV deve conter colunas: {required}")
        self.base_dir = Path(base_dir) if base_dir else Path(".")

    def get_image_path(self, row) -> Path:
        p = Path(row["image_path"])
        return p if p.is_absolute() else self.base_dir / p

    def generate_pairs(
        self,
        genuine_per_identity: int = 1,
        impostor_per_identity: int = 1,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Gera pares genuínos e impostores a partir do dataset.

        Amostragem genuína/impostora usa RNG com semente configurável (não segue
        a ordem do CSV). Retorna DataFrame com colunas:
        path1, path2, label (1/0), group1, group2, identity1, identity2.

        ``identity1`` e ``identity2`` vêm da coluna ``identity`` do CSV e são
        usadas no bootstrap por sujeito/identidade (A2).

        Regra de atribuição de grupo (RC9): pares genuínos têm group1 == group2.
        Pares impostores podem cruzar grupos e são atribuídos a AMBOS os grupos
        (group1 e group2); as auditorias por grupo usam as duas colunas, sem
        duplicar o par nas métricas globais.
        """
        pairs = []
        grouped = self.df.groupby("identity")
        identities = list(grouped.groups.keys())
        rng = np.random.default_rng(seed)

        # Pares genuínos (amostrados, não pela ordem do CSV)
        for identity, group in grouped:
            if len(group) < 2:
                continue
            indices = group.index.tolist()
            possible = []
            for pos, i in enumerate(indices):
                for j in indices[pos + 1 :]:
                    possible.append((i, j))
            if not possible:
                continue
            n_pick = min(genuine_per_identity, len(possible))
            picked_idx = rng.choice(len(possible), size=n_pick, replace=False)
            for pick in np.atleast_1d(picked_idx):
                i, j = possible[int(pick)]
                row_i = self.df.loc[i]
                row_j = self.df.loc[j]
                pairs.append(
                    {
                        "path1": str(self.get_image_path(row_i)),
                        "path2": str(self.get_image_path(row_j)),
                        "label": 1,
                        "group1": row_i["demographic_group"],
                        "group2": row_j["demographic_group"],
                        "identity1": row_i["identity"],
                        "identity2": row_j["identity"],
                    }
                )

        # Pares impostores (amostragem aleatória)
        impostor_pairs = set()
        target_impostors = impostor_per_identity * len(identities)
        max_tries = max(1000, target_impostors * 20)
        tries = 0
        while (
            len(impostor_pairs) < target_impostors
            and tries < max_tries
        ):
            tries += 1
            i, j = rng.choice(len(self.df), size=2, replace=False)
            row_i = self.df.iloc[i]
            row_j = self.df.iloc[j]
            if row_i["identity"] == row_j["identity"]:
                continue
            key = tuple(
                sorted(
                    [
                        str(self.get_image_path(row_i)),
                        str(self.get_image_path(row_j)),
                    ]
                )
            )
            if key in impostor_pairs:
                continue
            impostor_pairs.add(key)
            pairs.append(
                {
                    "path1": str(self.get_image_path(row_i)),
                    "path2": str(self.get_image_path(row_j)),
                    "label": 0,
                    "group1": row_i["demographic_group"],
                    "group2": row_j["demographic_group"],
                    "identity1": row_i["identity"],
                    "identity2": row_j["identity"],
                }
            )

        return pd.DataFrame(pairs)
