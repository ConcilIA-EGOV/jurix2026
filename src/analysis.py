"""
Etapa 3 — Análise Estrutural de Obrigações

Responsabilidade: para cada registro classificado como "Deontic obligation"
ou "Deontic prohibition" na Etapa 2, enviar o texto ao LLM junto com
contexto hierárquico para que o modelo extraia os componentes semântico-
jurídicos da obrigação (addressees, predicate, targets, specifications,
pre-conditions, beneficiaries).

Provedor: Google AI Studio (API nativa — generateContent) com Gemma 4.
O output é JSON (lista de obrigações), cada uma com extraction_method
por elemento.

O processamento é incremental: registros já analisados (que possuem
campo ``analysis``) são pulados.  O dataset é salvo a cada
``SAVE_EVERY`` registros para resiliência contra interrupções.

Input:  ``data/processed/obligations_filtered/{DATASET}/{DATASET}.json``
Output: ``data/processed/obligations_analysis/{DATASET}/{DATASET}.json``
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
# Modelo próprio da Etapa 3: o 2x2 de 22/08/2026 mostrou que o 26B produz
# alucinação em campo de texto longo (ver HANDBOOK cap. 13).  Escopado em
# ANALYSIS_MODEL para não alterar a proveniência da Etapa 2, que já rodou
# inteira em 26B e compartilharia GOOGLE_MODEL.
GOOGLE_MODEL = os.getenv("ANALYSIS_MODEL") or os.getenv("GOOGLE_MODEL", "gemma-4-31b-it")
GOOGLE_ENDPOINT_BASE = os.getenv(
    "GOOGLE_ENDPOINT",
    "https://generativelanguage.googleapis.com/v1beta",
)
LLM_ENDPOINT = f"{GOOGLE_ENDPOINT_BASE}/models/{GOOGLE_MODEL}:generateContent"

LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 4000  # maior que filtering — output de análise é mais extenso
LLM_TOP_P = 0.9
REQUEST_TIMEOUT = 180  # seconds — mais tempo que filtering
MAX_RETRIES = 4
RETRY_DELAY = 8  # seconds — base do backoff exponencial (8/16/32/64, teto 90)
RETRY_MAX_WAIT = 90
SAVE_EVERY = 10
# Google free tier: 15 RPM → 4s entre requests
REQUEST_DELAY = 4.0

FILTERED_DIR = Path("data/processed/obligations_filtered")
ANALYSIS_DIR = Path("data/processed/obligations_analysis")
PROMPTS_DIR = Path("data/raw/prompts")

# Dois prompts convivem: o v1 original serve de baseline reproduzível, o v2
# corrige os rótulos do Example 4 e adiciona as regras de cópia literal.
SYSTEM_PROMPT_V1 = PROMPTS_DIR / "obligation_analysis_system.txt"
SYSTEM_PROMPT_V2 = PROMPTS_DIR / "obligation_analysis_system_v2.txt"
SYSTEM_PROMPT_FILE = PROMPTS_DIR / os.getenv(
    "ANALYSIS_SYSTEM_PROMPT", "obligation_analysis_system_v2.txt"
)
USER_PROMPT_FILE = PROMPTS_DIR / "obligation_analysis_user.txt"

# Tipos de interesse para a Etapa 3
TYPES_OF_INTEREST = ["Deontic obligation", "Deontic prohibition"]

OBLIGATION_TYPES = [
    "Obligation of Action",
    "Obligation of Being",
]

EXTRACTION_METHODS = [
    "Stated",
    "Context",
    "Background-Knowledge",
    "None",
]

# ---------------------------------------------------------------------------
# Schema para structured output do Google (responseSchema)
# ---------------------------------------------------------------------------

_ELEMENT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "extraction_method": {
            "type": "STRING",
            "enum": EXTRACTION_METHODS,
        },
        "value": {"type": "STRING", "nullable": True},
    },
    "required": ["extraction_method", "value"],
}

_PREDICATE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "extraction_method": {
            "type": "STRING",
            "enum": EXTRACTION_METHODS,
        },
        "value": {"type": "STRING", "nullable": True},
        "verb": {
            "type": "STRING",
            "enum": ["active", "passive"],
        },
    },
    "required": ["extraction_method", "value", "verb"],
}

RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "ObligationTypeClassification": {
                "type": "STRING",
                "enum": OBLIGATION_TYPES,
            },
            "Addressees": {
                "type": "ARRAY",
                "items": _ELEMENT_SCHEMA,
            },
            "Predicate": _PREDICATE_SCHEMA,
            "Targets": {
                "type": "ARRAY",
                "items": _ELEMENT_SCHEMA,
            },
            "Specifications": {
                "type": "ARRAY",
                "items": _ELEMENT_SCHEMA,
            },
            "Pre-Conditions": {
                "type": "ARRAY",
                "items": _ELEMENT_SCHEMA,
            },
            "Beneficiaries": {
                "type": "ARRAY",
                "items": _ELEMENT_SCHEMA,
            },
        },
        "required": [
            "ObligationTypeClassification",
            "Addressees",
            "Predicate",
            "Targets",
            "Specifications",
            "Pre-Conditions",
            "Beneficiaries",
        ],
    },
}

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


def _is_of_interest(record: dict) -> bool:
    """Verifica se o registro foi classificado como tipo de interesse na Etapa 2."""
    pd = record.get("potential_deontic")
    if not pd:
        return False
    filtering = pd[0].get("filtering")
    if not filtering:
        return False
    classification = filtering.get("output", {}).get("classification", "")
    return classification in TYPES_OF_INTEREST


def _already_analysed(record: dict) -> bool:
    """Verifica se o registro já possui campo ``analysis``."""
    pd = record.get("potential_deontic")
    if not pd:
        return False
    return "analysis" in pd[0]


def _call_google(system_prompt: str, user_prompt: str) -> dict:
    """Chama Gemma via API nativa do Google (generateContent).

    Structured output com schema de análise estrutural.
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
            "responseSchema": RESPONSE_SCHEMA,
        },
    }

    url = f"{LLM_ENDPOINT}?key={GOOGLE_AI_KEY}"

    decoder = json.JSONDecoder()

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

            candidates = data.get("candidates", [])
            if not candidates:
                raise ValueError("Empty candidates in response")

            # finish_reason nomeia a falha em vez de deixá-la virar um
            # JSONDecodeError genérico mais adiante.  RECITATION (filtro
            # anti-recitação do Google) e MAX_TOKENS foram ambos observados
            # no 2x2 de 22/08/2026.
            finish_reason = candidates[0].get("finishReason")
            parts = candidates[0].get("content", {}).get("parts", [])
            if not parts or not (parts[0].get("text") or "").strip():
                raise ValueError(
                    f"Resposta vazia (finishReason={finish_reason})"
                )
            if finish_reason == "MAX_TOKENS":
                raise ValueError(
                    f"Resposta truncada em {LLM_MAX_TOKENS} tokens "
                    f"(finishReason=MAX_TOKENS)"
                )

            content = parts[0]["text"]
            usage = data.get("usageMetadata", {})

            # raw_decode para no primeiro JSON válido — ignora dados
            # extras que o Gemma às vezes concatena após o array
            stripped = content.strip()
            parsed, end = decoder.raw_decode(stripped)

            # Não descartar o excedente em silêncio: a cerca ``` é inócua,
            # mas qualquer outra coisa pode ser conteúdo perdido.
            leftover = stripped[end:].strip()
            if leftover and leftover.strip("`").strip():
                print(f"  [aviso] excedente descartado: {leftover[:120]!r}")

            return {
                "obligations": parsed,
                "finish_reason": finish_reason,
                "prompt_tokens": usage.get("promptTokenCount", 0),
                "completion_tokens": usage.get("candidatesTokenCount", 0),
            }

        except Exception as e:
            last_error = e
            if attempt <= MAX_RETRIES:
                wait = min(RETRY_MAX_WAIT, RETRY_DELAY * 2 ** (attempt - 1))
                print(f"  [retry {attempt}/{MAX_RETRIES}] {e} — aguardando {wait}s")
                time.sleep(wait)

    raise RuntimeError(
        f"LLM call failed after {MAX_RETRIES + 1} attempts: {last_error}"
    )


# ---------------------------------------------------------------------------
# Função principal
# ---------------------------------------------------------------------------


def obligation_analysis(dataset_name: str) -> None:
    """Executa a análise estrutural de obrigações via LLM (Etapa 3).

    Para cada registro classificado como "Deontic obligation" ou
    "Deontic prohibition" na Etapa 2, mas ainda sem campo ``analysis``,
    envia o texto + contexto hierárquico ao LLM e armazena os
    componentes extraídos no campo ``analysis`` dentro de
    ``potential_deontic[0]``.
    """
    filtered_path = FILTERED_DIR / dataset_name / f"{dataset_name}.json"
    output_path = ANALYSIS_DIR / dataset_name / f"{dataset_name}.json"

    if not filtered_path.exists():
        print(f"[Etapa 3] Arquivo filtrado não encontrado: {filtered_path}")
        return

    # Se o output já existe, trabalhar nele (retomada); senão, copiar do filtrado
    if output_path.exists():
        work_path = output_path
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(filtered_path, output_path)
        work_path = output_path

    with open(work_path, encoding="utf-8") as f:
        records: list[dict] = json.load(f)

    # Índice por par_id para resolver cadeias parent_id
    index: dict[str, dict] = {r["par_id"]: r for r in records}

    system_prompt = _load_prompt(SYSTEM_PROMPT_FILE)
    user_template = _load_prompt(USER_PROMPT_FILE)

    # Filtrar registros pendentes:
    # - é de interesse (obligation ou prohibition)
    # - a primeira entrada NÃO tem campo "analysis" (ainda não analisado)
    to_analyse = [
        (i, rec)
        for i, rec in enumerate(records)
        if _is_of_interest(rec)
        and not _already_analysed(rec)
    ]

    total = len(to_analyse)
    total_of_interest = sum(1 for r in records if _is_of_interest(r))
    already_done = total_of_interest - total

    if total == 0:
        print(f"[Etapa 3] {dataset_name}: nenhum registro pendente de análise.")
        return

    print(f"[Etapa 3] Análise estrutural de obrigações — {dataset_name}")
    print(f"  Registros de interesse (obligation + prohibition): {total_of_interest}")
    print(f"  Já analisados: {already_done}")
    print(f"  Pendentes: {total}")
    print(f"  Modelo: {GOOGLE_MODEL}")
    print(f"  Temperatura: {LLM_TEMPERATURE}")
    print()

    errors = 0
    saved_since = 0
    type_counts: dict[str, int] = {}

    for idx_in_batch, (rec_idx, rec) in enumerate(
        tqdm(to_analyse, desc="Etapa 3 Analysis")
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

            rec["potential_deontic"][0]["analysis"] = {
                "output": result["obligations"],
                "tokens": {
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["completion_tokens"],
                },
                "metadata": {
                    "llm_model": GOOGLE_MODEL,
                    "provider": "google",
                    "timestamp": timestamp,
                    "finish_reason": result.get("finish_reason"),
                    "system_prompt": SYSTEM_PROMPT_FILE.name,
                },
            }

            # Contabilizar tipos de obrigação
            for obl in result["obligations"]:
                ot = obl.get("ObligationTypeClassification", "Unknown")
                type_counts[ot] = type_counts.get(ot, 0) + 1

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
    print(f"[Etapa 3] {dataset_name}: concluído")
    print(f"  Analisados: {total - errors}")
    print(f"  Erros: {errors}")
    print(f"  Tipos de obrigação encontrados:")
    for ot in OBLIGATION_TYPES:
        n = type_counts.get(ot, 0)
        if n > 0:
            print(f"    {ot}: {n}")
