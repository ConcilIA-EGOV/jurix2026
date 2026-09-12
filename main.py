"""
Obligation Extraction for Compliance — Pipeline Principal
Projeto Concilia — Colaboração Brasil–Itália

Pipeline automatizado de extração e análise estruturada de
obrigações legais em textos regulatórios.
"""

from dotenv import load_dotenv

load_dotenv()

import os

from src.analysis import obligation_analysis
from src.deontic import detect_deontic, propagate_deontic
from src.filtering import obligation_filtering


def main() -> None:
    dataset_name = os.getenv("DATASET_NAME", "PLIA")
    print(f"[Pipeline] Iniciando processamento do dataset: {dataset_name}")

    # Etapa 1 — Detecção de obrigações potenciais
    # Entrada: dataset estruturado em data/raw/datasets/{dataset_name}.json
    # Detecção de modais deônticos (regex)
    detect_deontic(dataset_name)
    # Propagação da classificação de pais para filhos
    propagate_deontic(dataset_name)

    # Etapa 2 — Filtragem via LLM (classificação deôntica)
    obligation_filtering(dataset_name)

    # Etapa 3 — Análise estrutural de obrigações
    obligation_analysis(dataset_name)

    # Etapa 4 — Validação e avaliação
    # TODO: implementar step4_validation.py

    # Etapa 5 — Pós-processamento e exportação
    # TODO: implementar step5_export.py

    print("[Pipeline] Concluído.")


if __name__ == "__main__":
    main()
