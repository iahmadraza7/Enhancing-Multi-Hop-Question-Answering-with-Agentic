# Enhanced ReAct Multi-Hop QA System

Research-grade ReAct pipeline for HotpotQA (multi-hop QA + supporting facts) and FEVER (claim verification + evidence). The system combines dense retrieval, cross-encoder reranking, LLM-based reasoning, and self-verification with reproducible logging and caching.

---

## Highlights

- **Dense Retrieval + Reranking**: Sentence-transformer embeddings indexed in FAISS with cross-encoder reranking that preserves sentence indices for evidence tracking.
- **Robust ReAct Agent**: Strict Thought/Action parsing with automatic format-repair attempts and optional query rewriting.
- **Self-Verification**: Configurable verifier LLM that returns SUPPORTS / REFUTES / INSUFFICIENT with confidence-based abstention.
- **Multi-LLM Support**: Groq (policy), Gemini (verification/query rewriting), and Ollama backends wired through `src/llm/llm_factory.py`. DummyLLM is only available via explicit `--allow-dummy`.
- **Per-Model Outputs & Caching**: Each run writes to `outputs/<backend>_<model>/<dataset>/` and caches trajectories under `outputs/cache/<backend>_<model>/<dataset>/example_id.json`.
- **Debug Utilities**: Retrieval sanity checker (`scripts/debug_retrieval.py`) and interactive trajectory inspection (`scripts/inspect_trajectory.py`).

---

## Setup

```bash
git clone <repo>
cd <repo>
pip install -r requirements.txt
```

### LLM Credentials

Set the API keys for the LLMs you plan to use:

```bash
export GROQ_API_KEY="..."
export GEMINI_API_KEY="..."
# Ollama is local (see https://ollama.ai) and requires the models to be pulled.
```

The evaluation scripts halt if a real LLM cannot be initialized. Pass `--allow-dummy` only for offline debugging or CI.

### Datasets

Download HotpotQA and FEVER files into `dataset/`:

```
dataset/
├── hotpot_train_v1.1.json
├── hotpot_dev_distractor_v1.json
├── hotpot_dev_fullwiki_v1.json
├── hotpot_test_fullwiki_v1.json
└── fever.jsonl
```

HotpotQA downloads: https://hotpotqa.github.io  
FEVER download: https://fever.ai

---

## Quick Start

### 1. Build the corpus + FAISS index

```bash
python scripts/build_wiki_index.py \
  --train-path dataset/hotpot_train_v1.1.json \
  --corpus-output indices/wiki_passages.parquet \
  --index-output indices/faiss_index.bin \
  --embedding-model multi-qa-mpnet-base-dot-v1 \
  --device cuda
```

### 2. Run HotpotQA evaluation

```bash
python scripts/run_hotpot_dev.py \
  --dataset distractor \
  --index-path indices/faiss_index.bin \
  --max-examples 25 \
  --output-dir outputs/hotpot_dev \
  --cache-dir outputs/cache
```

Key flags:

- `--cache-dir` + `--no-cache`: enable/disable trajectory caching under `outputs/cache/<backend>_<model>/<dataset>/`.
- `--allow-dummy`: explicit opt-in to DummyLLM fallback (default is to raise on failures).
- `--use-query-rewriter`, `--use-reranker`: toggle extra components; query rewriting falls back to disabled if its LLM fails.

### 3. Run FEVER evaluation

```bash
python scripts/run_fever_dev.py \
  --fever-path dataset/fever.jsonl \
  --max-examples 25 \
  --output-dir outputs/fever_dev \
  --cache-dir outputs/cache
```

### 4. Compare multiple LLMs sequentially

```bash
python scripts/run_multi_model_eval.py \
  --models ollama:llama3.2:3b ollama:mistral:7b groq:llama-3.1-8b-instant \
  --dataset distractor \
  --max-examples 20 \
  --output-dir outputs/multi_model_comparison \
  --cache-dir outputs/cache
```

Each model writes to `outputs/multi_model_comparison/<backend>_<model>/<dataset>/`.

---

## Debug Utilities

- `scripts/debug_retrieval.py "Scott Derrickson Ed Wood"` → prints top retrieved titles/snippets and warns if expected keywords are missing.
- `scripts/inspect_trajectory.py --task hotpot --example-idx 3 --allow-dummy` → runs a single example with verbose logging (requires real LLM unless `--allow-dummy`).

---

## Architecture Overview

```
dataset loader → wiki corpus builder → FAISS dense retriever → cross-encoder reranker
→ ReAct loop (search / lookup / finish) → self-verifier → evidence extraction → metrics/logging
```

### Data (`src/data/`)

- **hotpot_loader.py** / **fever_loader.py**: load normalized examples.
- **wiki_corpus_builder.py**: builds sentence-level passages with title/doc_id metadata.

### Retrieval (`src/retrieval/`)

- **dense_index_faiss.py**: DenseRetriever + FAISS index, now with `debug_query`.
- **reranker.py**: CrossEncoder reranker that keeps `sentence_idx` intact (BM25 stub is experimental).

### Agent (`src/agent/`)

- **prompt_templates.py**: Few-shot prompts for Hotpot/FEVER and verifier.
- **actions.py**: Search/lookup/finish actions with optional query rewriting.
- **react_loop.py**: Core ReAct loop with regex-based parsing and auto repair.
- **self_verification.py**: Confidence-aware verifier returning SUPPORTS/REFUTES/INSUFFICIENT.

### Evaluation (`src/eval/`)

- **evidence_extraction.py**: Sentence-level evidence extraction aligned with metrics.
- **eval_hotpot.py / eval_fever.py**: Dataset runners with optional trajectory caching.

### Utilities (`src/utils/`)

- **config.py**: Centralized `SystemConfig` + defaults (Hotpot/FEVER use sentence-level corpora).
- **cache_utils.py**: JSON cache for trajectories.
- **logging_utils.py**: Save metrics/results/trajectories to disk.

---

## Outputs & Caching

Single-model runs write to `outputs/<name>/` (configurable). Multi-model runs are always separated:

```
outputs/
└── multi_model_comparison/
    ├── comparison_summary.json
    ├── groq_llama-3.1-8b-instant/distractor/
    │   ├── metrics.json
    │   ├── results.jsonl
    │   └── trajectories.jsonl
    └── ollama_llama3.2_3b/distractor/
        └── ...
```

Caching lives under `outputs/cache/<backend>_<model>/<dataset>/<example_id>.json`. Cached trajectories include full steps, verification output, and retrieved passages, so recomputing metrics does not require re-querying LLMs.

---

## Development Tips

- **LLM Factory**: Add new backends in `src/llm/llm_factory.py`. Throw explicit errors if credentials are missing.
- **ColBERT / Experimental rerankers**: `RetrievalConfig.use_colbert` is reserved—setting it to `True` raises `NotImplementedError`.
- **Testing**: `python -m pytest tests/` exercises loaders, retrieval, ReAct loop, and the full pipeline (with DummyLLM).
- **DummyLLM**: Only used in tests or when `--allow-dummy` is passed; never silently substituted during evaluation.

---

## License

Research code. Use at your own discretion.

