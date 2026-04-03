# CogniStack
Structured knowledge. Smarter retrieval.

CogniStack is a modular, explainable retrieval pipeline for long documents. It transforms raw text into context-preserving chunks, builds multi-level knowledge representations, encodes them with layer-specific TF-IDF spaces, and retrieves results with weighted, interpretable scoring. The project supports both phase-by-phase execution and a single-command end-to-end flow.

## Single-Flow Run (Recommended)

Run the complete pipeline (Phases 1 to 6) in one decorated CLI flow:

```bash
python -m src.run_full_pipeline path/to/document.txt --tune-weights
```

Optional controls:

- `--query "your query"` for retrieval demo output
- `--output-dir output` to change artifact location
- `--skip-evaluation` if you only want build + retrieval
- `--disable-expansion` to test retrieval without query expansion

Main generated artifacts:

- `output/chunks.json`
- `output/pyramid.json`
- `output/encoding/`
- `output/flow_retrieval_results.json`
- `output/flow_evaluation_report.json` (unless skipped)
- `output/flow_summary.json`

## Phase 1: Ingestion (Sliding Window Chunking)

This phase converts a raw `.txt` document into context-preserving chunks that are:

- self-contained
- context-rich
- non-redundant

### Implemented rules

- Chunk size defaults to `700` words (`500` min, `1000` max)
- Overlap defaults to `20%` (within your 15-25% guideline)
- Splits happen on paragraph and sentence boundaries to avoid cutting meaning mid-sentence
- Tiny final tails are merged into the previous chunk so final chunks remain context-rich

### Project structure

```
src/
	ingestion/
		chunker.py
	pyramid/
	retrieval/
	utils/
		text.py
		run_ingestion.py
```

### Install

```bash
pip install -r requirements.txt
```

### Run Phase 1

```bash
python -m src.run_ingestion path/to/document.txt --output output/chunks.json
```

Optional tuning flags:

- `--target-words` (default: `700`)
- `--min-words` (default: `500`)
- `--max-words` (default: `1000`)
- `--overlap-ratio` (default: `0.2`)

### Output format

Each chunk is stored as a dictionary in memory and can be exported as JSON:

```json
{
	"chunk_id": 1,
	"text": "...",
	"word_count": 742,
	"start_sentence_index": 0,
	"end_sentence_index": 24
}
```

## Phase 2: Knowledge Pyramid (Representation Layer)

This phase transforms each chunk into a multi-representation unit:

- `raw_text`: full chunk context
- `summary`: compressed meaning (first + last sentence heuristic)
- `category`: one stable high-level label
- `keywords`: domain-focused signal terms

### Run Phase 2

```bash
python -m src.build_knowledge_pyramid output/chunks.json --output output/pyramid.json
```

Optional flag:

- `--max-keywords` (default: `12`)

### Phase 2 output format

```json
{
	"chunk_id": 1,
	"raw_text": "...",
	"summary": "...",
	"category": "Reliability & Trust",
	"keywords": ["factual", "trust", "manufacturing"],
	"metadata": {
		"word_count": 700,
		"start_sentence_index": 0,
		"end_sentence_index": 41
	}
}
```

## Phase 3: TF-IDF Vectorization (Encoding Layer)

This phase creates independent TF-IDF vector spaces for:

- `raw_text` (broad context)
- `summary` (focused meaning)
- `keywords` (high precision)

### Key behavior

- Layer-specific vectorizers (independent vocabularies)
- Stopword removal and frequency controls for cleaner signals
- Fit once and persist artifacts for reuse in retrieval

### Run Phase 3

```bash
python -m src.build_tfidf_encoding output/pyramid.json --output-dir output/encoding
```

### Saved artifacts

- `output/encoding/raw_matrix.npz`
- `output/encoding/summary_matrix.npz`
- `output/encoding/keywords_matrix.npz`
- `output/encoding/vectorizers.pkl`
- `output/encoding/metadata.json`

## Phase 4: Weighted Multi-Layer Retrieval (Core Intelligence)

This phase combines similarity signals from:

- raw layer (depth)
- summary layer (clarity)
- keywords layer (precision)

### Key behavior

- Uses weighted fusion (not max-only selection)
- Calibrates per-layer scores to keep combination balanced
- Returns interpretable output with layer-wise contributions

### Run Phase 4

```bash
python -m src.run_weighted_retrieval "how to reduce hallucination risk in manufacturing" --top-k 3
```

Optional controls:

- `--raw-weight` (default: `0.5`)
- `--summary-weight` (default: `0.3`)
- `--keyword-weight` (default: `0.2`)
- `--pyramid` (default: `output/pyramid.json`)
- `--encoding-dir` (default: `output/encoding`)
- `--output` to save ranked results as JSON

## Phase 5: Query Handling (Input Layer)

This phase prepares user input for stronger retrieval by adding:

- query normalization (lowercase + token cleanup)
- lightweight query expansion (domain synonym mapping)
- retrieval on the same weighted multi-layer engine

### Run Phase 5

```bash
python -m src.run_query_retrieval "How can AI reduce hallucination risk in MSMEs?" --top-k 3
```

Optional controls:

- `--disable-expansion` to use normalization only
- `--raw-weight`, `--summary-weight`, `--keyword-weight`
- `--output` (default: `output/phase5_results.json`)

### Phase 5 output includes

- `original_query`
- `normalized_query`
- `expansion_terms`
- `retrieval_query`
- ranked results with layer-wise explainability

## Phase 6: Evaluation and Tuning

This phase validates retrieval quality across query styles and tunes layer weights.

### Included evaluation coverage

- factual queries
- conceptual queries
- keyword-focused queries

### What the report includes

- overall evaluation score
- score by query type
- failure case list with diagnostics
- optional tuned best weights

### Run Phase 6

```bash
python -m src.run_evaluation_tuning --tune-weights --output output/phase6_report.json
```

Optional controls:

- `--top-k` (default: `3`)
- `--disable-expansion`
- `--cases path/to/cases.json` for custom benchmarks
- `--tuning-step` (default: `0.1`)
- `--min-weight` (default: `0.1`)

## Phase 6.1: Targeted Refinement Loop

Use this step to improve specific failure patterns found in Phase 6 (for example, conceptual-query misses).

### Recommended workflow

- inspect failed cases from `output/phase6_report.json`
- refine query handling rules in `src/retrieval/query_handler.py`
- re-run tuning/evaluation and compare reports

### Re-run command

```bash
python -m src.run_evaluation_tuning --tune-weights --output output/phase6_1_report.json
```

### Compare baseline vs refined

- baseline report: `output/phase6_report.json`
- refined report: `output/phase6_1_report.json`
- comparison summary: `output/phase6_1_comparison.json`

## Phase 6.2: Intent-Emphasis Refinement

This pass improves conceptual-query ranking by strengthening intent tokens and domain-specific expansions in query handling.

### Re-run command

```bash
python -m src.run_evaluation_tuning --tune-weights --output output/phase6_2_report.json
```

### Compare Phase 6.1 vs 6.2

- phase 6.1 report: `output/phase6_1_report.json`
- phase 6.2 report: `output/phase6_2_report.json`
- comparison summary: `output/phase6_2_comparison.json`
