# Omni — NVIDIA NIM Documentation Assistant

Omni answers questions about deploying NVIDIA NIM by combining two kinds of data in one agent: **unstructured documentation** (retrieval-augmented generation over the official NIM docs) and **structured data** (a SQL table of supported models, GPUs, VRAM and precision). A custom ReAct loop lets the LLM decide which tool to call, call both when needed, and ground its answer in what the tools return.

> **Status (Nov 2026): in progress, runs locally.** Built with Claude Code as a coding assistant. Not deployed yet. The knowledge base was audited against the live docs and rebuilt in Nov 2026; see [Knowledge-base audit](#knowledge-base-audit-nov-2026).

**Evaluation:** 15 test questions, 15/15 completed, faithfulness 1.00, scored claim by claim by an LLM judge. See [Evaluation](#evaluation) for what this does and does not measure.

**Example question:** *"Which models need an H100, and what deployment steps does NIM require for them?"*
The agent queries the model catalog for H100 models, searches the docs for deployment steps, and returns one answer with its sources and the reasoning steps it took.

## Architecture

```
Streamlit chat UI (app.py)
        |  POST /ask
        v
FastAPI + Pydantic (main.py)
        |
        v
ReAct agent loop (agent.py)  <---->  Gemini (function calling, manual loop)
        |                |
        v                v
search_documentation   query_model_catalog
(retrieve.py)          (tools.py)
        |                |
        v                v
Postgres + pgvector (Docker)
  doc_chunks: 384-d embeddings + full-text index
  model_catalog: structured model facts
```

## How it works

**Data pipeline**
1. `ingest.py` reads the docs' official page index (`llms.txt`) and downloads the Markdown copy of every page asynchronously (aiohttp). Markdown keeps tables and code blocks intact.
2. `chunk.py` splits each page into chunks of about 400 words with overlap, cutting only at line breaks so code blocks and table rows stay readable, and keeps title and URL as metadata.
3. `embed.py` embeds chunks with `all-MiniLM-L6-v2` (384 dimensions, runs locally) and stores them in pgvector.
4. `clean_catalog.py` / `load_catalog.py` clean a hand-built CSV of 8 NIM-supported models with Pandas and load it into a Postgres table (`model_name`, `required_gpu`, `min_vram_gb`, `supported_precision`, `deployment_type`).

**Hybrid retrieval** (`retrieve.py`): semantic search (pgvector cosine distance) plus keyword search (Postgres full-text search), merged, de-duplicated and cut to the top 5. Keyword search catches exact terms such as model and flag names that embeddings can blur.

**Agent** (`agent.py`): automatic function calling is switched off and the loop runs step by step: generate, check for tool calls, run the tools, feed results back, repeat (max 5 turns). Two tools: `search_documentation` and `query_model_catalog`. The system instruction forces the catalog tool for any question that names a model, GPU, VRAM or precision, and says to call both tools when unsure. Each response returns the answer, sources and the list of reasoning steps. The loop is implemented explicitly rather than through the SDK's automatic function calling, so every step can be seen and logged.

## Evaluation

15 questions across three types: 5 catalog-only, 5 docs-only, 5 compound (need both tools). Run with `src/evaluate.py`.

**Metric: faithfulness, scored claim by claim.** A Gemini judge lists every factual claim in an answer and marks each one supported or not by the text the agent retrieved; the score is supported claims divided by all claims (the method RAGAS uses; RAGAS itself failed to import with my dependency versions). The judge runs at temperature 0 and prints each unsupported claim, so every lost point can be traced to a sentence.

| Run | Knowledge base | Agent prompt | Judge | Completed | Faithfulness |
|---|---|---|---|---|---|
| Aug 2026 | 51 pages, 211 chunks | original | single score | 15/15 | 0.93 |
| Nov 26, 2026 | 62 pages, 373 chunks | original | single score | 15/15 | 0.89 |
| same answers, re-scored | 62 pages, 373 chunks | original | claim by claim | 15/15 | 0.92 |
| Nov 26, 2026 (current) | 62 pages, 373 chunks | with grounding rules | claim by claim | 15/15 (3 needed a retry after Gemini 503s) | 1.00 (all 15 scored; the judge call for one question timed out and was re-run on Dec 1) |

How to read this:
- The first two rows differ by less than one question's worth of score; with 15 questions that is not a real change.
- The claim-by-claim judge showed where points were lost: the agent was adding general knowledge that the tools had not returned (for example, explaining what FP8 means). I added grounding rules to the system prompt (state only what the tools returned; say so when the docs do not cover something), and those unsupported claims disappeared.
- **1.00 does not mean the agent is always right.** It means that, on these questions, it did not state things its sources do not support.

**What faithfulness misses (found by reading the answers):**
- Asked for the difference between "NIM Day 0" and "NIM Certified", the agent describes NIM vs NIM Certified without saying that "Day 0" is not in the docs. Every sentence is supported, so it scores 1.0.
- "How many GPUs does Llama 3.1 405B require?" returns VRAM and GPU type; the catalog has no GPU-count column, and the agent does not say so.
- One compound question was answered from the catalog alone, without searching the docs.

**Limitations:**
- Faithfulness only. Answer correctness against expected answers, and retrieval precision/recall, are not measured yet; they are the next additions.
- The judge is Gemini scoring Gemini.
- 15 questions is a small set, and answers vary from run to run.

## What went wrong and what I fixed

- **Routing bug.** The agent was answering model/GPU questions from documentation only and skipping the catalog tool. The evaluation exposed it; I tightened the system instruction so model-specific questions always call the catalog first.
- **Self-correction.** When a search for "Llama-3-70B" returned nothing, the agent retried with "Llama" on its own and found the row.
- **Upstream instability.** Gemini returned 503s, request timeouts and a model deprecation (twice). I added a 45-second timeout, automatic retries (after a pause) in the evaluation runner, a reusable `diagnose.py` that tests Postgres, embeddings and Gemini independently, and migrated models (now `gemini-3.1-flash-lite`).
- **Evaluation bug.** An earlier run saved error messages as if they were answers, which corrupted the scores. I changed the runner to score only successful answers and to report completion rate separately.

## Knowledge-base audit (Nov 2026)

I wrote `src/audit_ingest.py` to check whether Omni holds everything in the docs. It compares the saved pages with the docs' own Markdown copy of each page, then checks the chunks and the database.

| | Before | After |
|---|---|---|
| Pages | 51 saved, covering 50 of the 62 pages in the live index (12 missing; 1 saved page since removed upstream) | 62 of 62 |
| Pages with under 90% of the live page's words | 47 of 48 compared | re-run `audit_ingest.py` to confirm |
| Chunks | 211 | 373 |
| Database vs chunk file | match, no stale rows | match, no stale rows |

The "before" gap has two causes that this check cannot separate: the docs had changed since my August scrape (a new version and site format), and the first scraper parsed HTML and flattened tables and code. The fix covers both: ingestion now reads the official page index and downloads the Markdown copies, and the vector table was rebuilt from scratch. The audit is a word-overlap heuristic, not proof; it does not check images.

## Known issues

- **Catalog is small and hand-built** (8 models), is not yet cross-checked against the official support matrix, and has no GPU-count column. One row uses a "Day 0" deployment type that the current docs do not mention; it is under review, along with the eval question that uses the term.
- **Refusal is incomplete.** Grounding rules stopped the agent from adding outside knowledge, but it still does not always say when a term in the question is missing from the docs or catalog.
- **Hybrid merge is simple.** Cosine similarity and full-text rank are on different scales and are sorted together; reciprocal rank fusion would be more principled.
- **Chunking is by line and word count,** not by heading. Very long single lines (wide table rows) can exceed the target size.
- **Upstream flakiness.** The Gemini free tier times out at busy hours; the evaluation retries.

## Run locally

Requires Python 3.12, Docker and a Gemini API key.

```bash
git clone https://github.com/Rahulkulkarni2002/OMNI.git && cd OMNI
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

docker compose up -d        # pgvector/pgvector:pg16 as container "omni_db"
```

Create a `.env` file in the project root (it is git-ignored):

```
DATABASE_URL=postgresql://omni:omni_local_dev@localhost:5432/omni
GEMINI_API_KEY=your_key_here
```

Build the data, then start the app (scripts use relative paths, so run them from `src/`):

```bash
cd src
python ingest.py && python chunk.py && python embed.py
python audit_ingest.py --db  # optional: verify pages, content and database against the live docs
python load_catalog.py
python diagnose.py          # checks Postgres, embeddings and Gemini
python main.py              # terminal 1: API on :8000
streamlit run app.py        # terminal 2: UI on :8501
```

The Docker container stops when the machine sleeps; restart it with `docker start omni_db`.

## Roadmap: 8-week plan, status and deviations

Omni follows an 8-week build plan. Status as of Nov 2026, including where I deliberately changed the plan:

| Week | Topic | Status | What changed from the plan |
|---|---|---|---|
| 1 | Data engineering (scrape, clean, chunk) | Done, rebuilt Nov 2026 | Source is HTML docs, not PDFs. After an audit, ingestion now uses the docs' official page index and Markdown copies. |
| 2 | Database and vector layer | Done | pgvector inside Postgres in Docker; 373 chunks from 62 pages, verified against the source. |
| 3 | FastAPI backend and LLM | Partial | Uses Gemini (free tier) instead of Claude. Not done: one interface for several providers and local models; strict JSON output. |
| 4 | Hybrid RAG | Done | Semantic (pgvector) plus keyword (Postgres full-text), simple score merge. |
| 5 | Tool calling and ReAct | Done | Explicit step-by-step loop with automatic function calling disabled. Found and fixed a routing bug. |
| 6 | Frontend | Partial | Streamlit chat with reasoning steps and sources. No file upload and no Plotly charts yet. |
| 7 | Evaluation | Partial | Custom claim-by-claim faithfulness judge (RAGAS would not install cleanly); 15/15 completion, results in the Evaluation section. Not done: answer-correctness checks, saving trajectories as a dataset, fine-tuning (SFT). |
| 8 | Deployment | Not started | Next: hosted Postgres with pgvector, Streamlit Community Cloud, Dockerfiles, Docker Compose for the full stack, CI. |

**Next steps, in order:** review the catalog against the support matrix, add gold-answer correctness checks to the evaluation, then deployment.

**Later, optional:** MCP server for the tools, charts, file upload, multiple LLM providers (including a local Ollama model), retrieval-quality metrics, and a larger evaluation set.

## License

Copyright (c) 2026 Rahul Kulkarni. All rights reserved.

This code is published for viewing and evaluation only (for example by
recruiters and hiring managers). No permission is granted to copy, modify,
distribute or use it, in whole or in part, without the author's written
permission.
