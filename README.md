# Obligation Extraction for Compliance

**Transparency artifact — ICAIL 2027**

Pipeline for the automated extraction and structured analysis of legal
obligations from regulatory texts, applied to the Brazilian AI bill
(Projeto de Lei de Inteligência Artificial).

This repository contains the minimum required to understand and reproduce
the method: the pipeline code, the exact LLM prompts, and the run
configuration.

---

## 1. Pipeline overview

The pipeline processes a regulatory text through five stages. Each stage is
incremental and resumable: records that already carry their output field are
skipped, and the dataset is saved every 10 records.

| Stage | Module | Description |
|-------|--------|-------------|
| 1 — Potential obligation detection | `src/deontic.py` | Regex detection of deontic modals, plus propagation of the parent's classification to its children |
| **2 — Filtering** | `src/filtering.py` | LLM classification of each candidate into one of 7 deontic categories |
| **3 — Structural analysis** | `src/analysis.py` | LLM extraction of the obligation components (addressees, predicate, targets, specifications, pre-conditions, beneficiaries) |
| 4 — Validation | *(not implemented)* | Referenced as `step4_validation.py` in `main.py` |
| 5 — Export | *(not implemented)* | Referenced as `step5_export.py` in `main.py` |

Stages 2 and 3 are the two LLM stages evaluated in the paper.

---

## 2. Requirements

- Python 3.13+
- Install dependencies:

```
pip install -r requirements.txt
```

Dependencies are pinned in `requirements.txt`.

---

## 3. Configuration

Configuration is read from environment variables (loaded from a `.env` file
if present, via `python-dotenv`). No `.env` file is distributed with this
artifact.

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_AI_KEY` | — | API key for Google AI Studio. **Required.** |
| `GOOGLE_ENDPOINT` | `https://generativelanguage.googleapis.com/v1beta` | Native Google endpoint |
| `GOOGLE_MODEL` | `gemma-4-26b-a4b-it` | Model used by stage 2 (filtering) |
| `ANALYSIS_MODEL` | `gemma-4-31b-it` | Model used by stage 3 (analysis); falls back to `GOOGLE_MODEL` |
| `DATASET_NAME` | `PLIA` | Dataset to process |

The Google API is called through the **native** endpoint
(`/models/{model}:generateContent`), not the OpenAI-compatible one, because
Gemma requires the native endpoint for reliable structured output.
Gemma does not support the `system` role, so the system prompt is
concatenated to the user prompt.

---

## 4. Models and parameters

Each stage hard-codes its generation parameters in its module.

| Parameter | Stage 2 — Filtering | Stage 3 — Analysis |
|-----------|---------------------|--------------------|
| Model | `gemma-4-26b-a4b-it` | `gemma-4-31b-it` |
| `temperature` | `0.1` | `0.1` |
| `topP` | `0.9` | `0.9` |
| `maxOutputTokens` | `2000` | `4000` |
| `responseMimeType` | `application/json` | `application/json` |
| Request timeout | `120 s` | `180 s` |
| Max retries | `2` (3 attempts, fixed 5 s delay) | `4` (5 attempts, exponential backoff 8/16/32/64 s, capped at 90 s) |
| Delay between requests | `4.0 s` (Google free tier, 15 RPM) | `4.0 s` (Google free tier, 15 RPM) |
| Save interval | every 10 records | every 10 records |

Stage 2 returns a single object; stage 3 returns an array (one entry per
obligation found).

---

## 5. Prompts

The prompts are part of the method and are included in
`data/raw/prompts/`. The modules read them from that directory
(`PROMPTS_DIR` in `src/filtering.py` and `src/analysis.py`), so the paths
are preserved as in the original runs.

| File | Used by |
|------|---------|
| `obligation_filtering_system.txt` | Stage 2 — system prompt |
| `obligation_filtering_user.txt` | Stage 2 — user prompt template |
| `obligation_analysis_system_v2.txt` | Stage 3 — system prompt |
| `obligation_analysis_user.txt` | Stage 3 — user prompt template |

Stage 1 reads its deontic modal list from `data/raw/modals.txt`.

The user prompt templates use placeholders such as `@Sentence` and
`@HierarchicalContext`, replaced at runtime with the sentence and its
hierarchical context (the chain of ancestors up to the root).

---

## 6. Output provenance

Every processed record stores the provenance of its own result, so each
label can be audited without re-running the model.

Stage 2 writes to `potential_deontic[0].filtering`:

```
filtering:
  output:      { classification, justification }
  tokens:      { prompt_tokens, completion_tokens }
  metadata:    { llm_model, provider, timestamp }
```

Stage 3 writes to `potential_deontic[0].analysis`:

```
analysis:
  output:      [ { ObligationTypeClassification, Addressees, Predicate,
                   Targets, Specifications, Pre-Conditions, Beneficiaries } ]
  tokens:      { prompt_tokens, completion_tokens }
  metadata:    { llm_model, provider, timestamp, finish_reason, system_prompt }
```

`provider` is `google` and `timestamp` is UTC. Stage 3 additionally records
`system_prompt`, which identifies the prompt file used for that run.

### Stage 2 — the 7 deontic categories

`Deontic obligation`, `Deontic prohibition`, `Entitlement`, `Authorisation`,
`Constitutive statement`, `Definition`, `Not applicable`.

The label is constrained by a JSON schema enum, so no other value can be
produced.

### Stage 3 — extraction methods

Every extracted element is an object with `extraction_method` and `value`,
where `extraction_method` is one of `Stated`, `Context`,
`Background-Knowledge`, or `None`. Only `Background-Knowledge` values may be
the model's own wording; for `Stated` and `Context` the value must be an
exact substring of the sentence or of the hierarchical context respectively.

---

## 7. Data

The input regulatory texts are public documents and are **not** included in
this repository.

The pipeline expects a parsed dataset under `data/raw/datasets/` and writes:
- stage 2 output to `data/processed/obligations_filtered/{DATASET}/{DATASET}.json`
- stage 3 output to `data/processed/obligations_analysis/{DATASET}/{DATASET}.json`

---

## 8. Running

```
python main.py
```

The dataset is selected with `DATASET_NAME`. Stage 2 and stage 3 can also be
invoked directly:

```
from src.filtering import obligation_filtering
from src.analysis import obligation_analysis

obligation_filtering("PLIA")
obligation_analysis("PLIA")
```

Both are resumable: re-running skips records that already have their output
field.

### Implementation notes relevant to reproducibility

- Stage 3 parses responses with `json.JSONDecoder().raw_decode()` instead of
  `json.loads()`, because the model occasionally concatenates extra text
  after a valid JSON array. Only the first valid JSON value is kept, and any
  surplus is reported.
- Stage 3 fails explicitly on an empty response or on
  `finishReason == MAX_TOKENS`, instead of letting these become a generic
  JSON decode error.

---

## 9. License

MIT. See `LICENSE`.

---

## 10. Not included

For a description of the method only, the following are deliberately out of
scope: virtual environments, generated datasets, intermediate artifacts,
internal design notes, and any credentials.
