"""
Etapa 2 — Filtragem via LLM (Classificação Deôntica)

Responsabilidade: para cada registro com ``potential_deontic``, enviar
o texto ao LLM junto com seu **contexto hierárquico** (cadeia de
parent_id até a raiz), para que o modelo classifique a sentença em uma
das 7 categorias deônticas definidas na SPEC.

Provedor: Google AI Studio (API nativa — generateContent) com Gemma 4.
O structured output (responseMimeType + responseSchema) garante JSON
bem formado e classification restrito ao enum de 7 categorias.

O processamento é incremental: sentenças já classificadas (que possuem
campo ``filtering``) são puladas.  O dataset é salvo a cada
``SAVE_EVERY`` registros para resiliência contra interrupções.

Output: ``data/processed/obligations_filtered/{DATASET}/PLIA.json``
(cópia do dataset raw, enriquecida com campo ``filtering`` em cada
entrada de ``potential_deontic``).
"""

import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------

GOOGLE_AI_KEY = os.getenv("GOOGLE_AI_KEY", "")
GOOGLE_MODEL = os.getenv("GOOGLE_MODEL", "gemma-4-26b-a4b-it")
GOOGLE_ENDPOINT_BASE = os.getenv(
    "GOOGLE_ENDPOINT",
    "https://generativelanguage.googleapis.com/v1beta",
)
LLM_ENDPOINT = f"{GOOGLE_ENDPOINT_BASE}/models/{GOOGLE_MODEL}:generateContent"

LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 2000
LLM_TOP_P = 0.9
REQUEST_TIMEOUT = 120  # seconds
MAX_RETRIES = 2
RETRY_DELAY = 5  # seconds
SAVE_EVERY = 10
# Google free tier: 15 RPM → 4s entre requests
REQUEST_DELAY = 4.0

DATASETS_DIR = Path("data/raw/datasets")
PROCESSED_DIR = Path("data/processed/obligations_filtered")
PROMPTS_DIR = Path("data/raw/prompts")

SYSTEM_PROMPT_FILE = PROMPTS_DIR / "obligation_filtering_system.txt"
USER_PROMPT_FILE = PROMPTS_DIR / "obligation_filtering_user.txt"

CATEGORIES = [
    "Deontic obligation",
    "Deontic prohibition",
    "Entitlement",
    "Authorisation",
    "Constitutive statement",
    "Definition",
    "Not applicable",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_prompt(path: Path) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def _save_dataset(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def _build_hierarchical_context(record: dict, index: dict[str, dict]) -> str:
    """Percorre a cadeia ``parent_id`` até a raiz e monta o contexto.

    Retorna o contexto formatado do mais geral (capítulo) ao mais
    específico (elemento pai imediato).  O próprio registro **não** é
    incluído — ele vai em @Sentence.
    """
    chain: list[dict] = []
    parent_id = record.get("parent_id")
    while parent_id and parent_id in index:
        parent = index[parent_id]
        chain.append(parent)
        parent_id = parent.get("parent_id")

    if not chain:
        return "(Top-level element — no hierarchical context)"

    # chain está do mais próximo ao mais distante; inverter
    chain.reverse()

    lines: list[str] = []
    for depth, ancestor in enumerate(chain):
        indent = "  " * depth
        lines.append(f"{indent}{ancestor['text']}")

    return "\n".join(lines)


def _call_google(system_prompt: str, user_prompt: str) -> dict:
    """Chama Gemma via API nativa do Google (generateContent).

    Structured output com enum para ``classification``.
    Gemma não suporta role ``system`` — concatenado ao user prompt.
    """
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": system_prompt + "\n\n" + user_prompt}],
            }
        ],
        "generationConfig": {
            "temperature": LLM_TEMPERATURE,
            "maxOutputTokens": LLM_MAX_TOKENS,
            "topP": LLM_TOP_P,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "classification": {
                        "type": "STRING",
                        "enum": CATEGORIES,
                    },
                    "justification": {"type": "STRING"},
                },
                "required": ["classification", "justification"],
            },
        },
    }

    url = f"{LLM_ENDPOINT}?key={GOOGLE_AI_KEY}"

    last_error = None
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            resp = requests.post(
                url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()

            content = data["candidates"][0]["content"]["parts"][0]["text"]
            usage = data.get("usageMetadata", {})

            parsed = json.loads(content)

            return {
                "classification": parsed["classification"],
                "justification": parsed.get("justification", ""),
                "prompt_tokens": usage.get("promptTokenCount", 0),
                "completion_tokens": usage.get("candidatesTokenCount", 0),
            }

        except Exception as e:
            last_error = e
            if attempt <= MAX_RETRIES:
                print(f"  [retry {attempt}/{MAX_RETRIES}] {e}")
                time.sleep(RETRY_DELAY)

    raise RuntimeError(
        f"LLM call failed after {MAX_RETRIES + 1} attempts: {last_error}"
    )


# ---------------------------------------------------------------------------
# Função principal
# ---------------------------------------------------------------------------


def obligation_filtering(dataset_name: str) -> None:
    """Executa a classificação deôntica via LLM (Etapa 2).

    Para cada registro com ``potential_deontic`` mas sem ``filtering``,
    envia o texto + contexto hierárquico ao LLM e armazena a
    classificação no campo ``filtering`` dentro de
    ``potential_deontic[0]``.
    """
    raw_path = DATASETS_DIR / f"{dataset_name}.json"
    output_path = PROCESSED_DIR / dataset_name / f"{dataset_name}.json"

    # Se o output já existe, trabalhar nele (retomada); senão, copiar do raw
    if output_path.exists():
        work_path = output_path
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(raw_path, output_path)
        work_path = output_path

    with open(work_path, encoding="utf-8") as f:
        records: list[dict] = json.load(f)

    # Índice por par_id para resolver cadeias parent_id
    index: dict[str, dict] = {r["par_id"]: r for r in records}

    system_prompt = _load_prompt(SYSTEM_PROMPT_FILE)
    user_template = _load_prompt(USER_PROMPT_FILE)

    # Filtrar registros pendentes:
    # - tem potential_deontic (pelo menos uma entrada)
    # - a primeira entrada NÃO tem campo "filtering" (ainda não classificado)
    to_classify = [
        (i, rec)
        for i, rec in enumerate(records)
        if rec.get("potential_deontic")
        and "filtering" not in rec["potential_deontic"][0]
    ]

    total = len(to_classify)
    if total == 0:
        print(f"[Etapa 2] {dataset_name}: nenhum registro pendente de classificação.")
        return

    total_with_deontic = sum(1 for r in records if r.get("potential_deontic"))
    already_done = total_with_deontic - total

    print(f"[Etapa 2] Filtragem via LLM — {dataset_name}")
    print(f"  Registros com potential_deontic: {total_with_deontic}")
    print(f"  Já classificados: {already_done}")
    print(f"  Pendentes: {total}")
    print(f"  Modelo: {GOOGLE_MODEL}")
    print(f"  Temperatura: {LLM_TEMPERATURE}")
    print()

    errors = 0
    saved_since = 0
    counts: dict[str, int] = {}

    for idx_in_batch, (rec_idx, rec) in enumerate(
        tqdm(to_classify, desc="Etapa 2 Filtering")
    ):
        if REQUEST_DELAY > 0 and idx_in_batch > 0:
            time.sleep(REQUEST_DELAY)

        sentence_text = rec["potential_deontic"][0]["sentence"]
        context = _build_hierarchical_context(rec, index)

        user_prompt = (
            user_template
            .replace("@Sentence", sentence_text)
            .replace("@HierarchicalContext", context)
        )

        try:
            result = _call_google(system_prompt, user_prompt)
            timestamp = datetime.now(timezone.utc).isoformat()

            rec["potential_deontic"][0]["filtering"] = {
                "output": {
                    "classification": result["classification"],
                    "justification": result["justification"],
                },
                "tokens": {
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["completion_tokens"],
                },
                "metadata": {
                    "llm_model": GOOGLE_MODEL,
                    "provider": "google",
                    "timestamp": timestamp,
                },
            }

            cat = result["classification"]
            counts[cat] = counts.get(cat, 0) + 1

        except RuntimeError as e:
            print(f"\n  [ERRO] {rec['par_id']}: {e}")
            errors += 1

        saved_since += 1
        if saved_since >= SAVE_EVERY:
            _save_dataset(records, output_path)
            saved_since = 0

    # Salvar no final
    _save_dataset(records, output_path)

    print()
    print(f"[Etapa 2] {dataset_name}: concluído")
    print(f"  Classificados: {total - errors}")
    print(f"  Erros: {errors}")
    print(f"  Distribuição:")
    for cat in CATEGORIES:
        n = counts.get(cat, 0)
        if n > 0:
            print(f"    {cat}: {n}")
