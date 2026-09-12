"""
Sub-etapa C — Detecção de modais deônticos via regex

Responsabilidade: ler o dataset JSON, aplicar regex com a
lista de modais de data/raw/modals.txt, e preencher o campo
``potential_deontic`` de cada registro.

Estratégia: matching case-insensitive após normalização Unicode (remoção
de acentos) tanto do texto quanto dos modais.  Sem tokenização em sentenças
— o regex roda no campo ``text`` inteiro de cada registro.
"""

import json
import re
import unicodedata
from pathlib import Path

MODALS_PATH = Path("data/raw/modals.txt")
DATASETS_DIR = Path("data/raw/datasets")


def _strip_accents(text: str) -> str:
    """Remove acentos/diacríticos de *text* preservando a caixa original."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _load_modals(path: Path = MODALS_PATH) -> list[str]:
    """Carrega a lista de modais do arquivo .txt.

    Ignora linhas em branco e linhas começando com ``#``.
    Retorna as expressões já normalizadas (sem acentos).
    """
    modals: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            modals.append(_strip_accents(line))
    return modals


def _build_pattern(modals: list[str]) -> re.Pattern[str]:
    """Compila uma regex alternada (``modal1|modal2|...``) case-insensitive.

    Usa word boundaries (``\\b``) para evitar matches de substring
    (ex: 'tera' não deve casar dentro de 'interajam').
    """
    parts = [r"\b" + re.escape(m.strip()) + r"\b" for m in modals]
    return re.compile("|".join(parts), re.IGNORECASE)


def detect_deontic(dataset_name: str) -> None:
    """Executa a detecção de modais deônticos no dataset indicado.

    Lê ``data/raw/datasets/{dataset_name}.json``, preenche o campo
    ``potential_deontic`` de cada registro e salva o JSON de volta.
    """
    dataset_path = DATASETS_DIR / f"{dataset_name}.json"

    with open(dataset_path, encoding="utf-8") as f:
        records: list[dict] = json.load(f)

    modals = _load_modals()
    pattern = _build_pattern(modals)

    matched = 0
    for rec in records:
        text_norm = _strip_accents(rec.get("text", ""))
        match = pattern.search(text_norm)
        if match:
            rec["potential_deontic"] = [
                {
                    "sentence": rec["text"],
                    "modal_type": match.group(),
                }
            ]
            matched += 1
        else:
            rec["potential_deontic"] = []

    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    total = len(records)
    print(
        f"[Deontic] {dataset_name}: {matched}/{total} registros com modal "
        f"({matched / total * 100:.1f}%)"
    )


def propagate_deontic(dataset_name: str) -> None:
    """Propaga classificação deôntica de pais para filhos hierárquicos.

    Para cada registro sem ``potential_deontic``, caminha a cadeia de
    ``parent_id`` até encontrar um ancestral deôntico.  Se encontrar,
    preenche ``potential_deontic`` com ``modal_type: "parent_propagated"``
    e referência ao ancestral de origem.

    Deve ser chamada **após** ``detect_deontic`` e **antes** de
    ``llm_deontic_check``.
    """
    dataset_path = DATASETS_DIR / f"{dataset_name}.json"

    with open(dataset_path, encoding="utf-8") as f:
        records: list[dict] = json.load(f)

    by_id: dict[str, dict] = {r["par_id"]: r for r in records}

    propagated = 0
    for rec in records:
        if rec.get("potential_deontic"):
            continue  # já é deôntico (regex)

        # Sobe a cadeia hierárquica via parent_id
        cur_id = rec.get("parent_id")
        while cur_id:
            parent = by_id.get(cur_id)
            if parent is None:
                break
            if parent.get("potential_deontic"):
                rec["potential_deontic"] = [
                    {
                        "sentence": rec["text"],
                        "modal_type": "parent_propagated",
                        "propagated_from": cur_id,
                    }
                ]
                propagated += 1
                break
            cur_id = parent.get("parent_id")

    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    total = len(records)
    deontic = sum(1 for r in records if r.get("potential_deontic"))
    print(
        f"[Propagação] {dataset_name}: {propagated} registros propagados"
    )
    print(
        f"  Total com potential_deontic (regex + propagação): "
        f"{deontic}/{total} ({deontic / total * 100:.1f}%)"
    )
