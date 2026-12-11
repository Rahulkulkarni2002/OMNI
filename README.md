# Omni — NVIDIA NIM Documentation Assistant

Omni answers questions about deploying NVIDIA NIM by combining two kinds of data in one agent: **unstructured documentation** (retrieval-augmented generation over the official NIM docs) and **structured data** (a SQL table of supported models with their precisions, GPU counts and verified GPUs, generated from NVIDIA's Support Matrix). A custom ReAct loop lets the LLM decide which tool to call, call both when needed, and ground its answer in what the tools return.

> Runs locally and in Docker. The knowledge base was audited against the live docs and rebuilt in Nov 2026, and the model catalog was rebuilt from NVIDIA's Support Matrix in Dec 2026; see [Knowledge-base audit](#knowledge-base-audit-nov-2026) and [What went wrong and what I fixed](#what-went-wrong-and-what-i-fixed).

**Evaluation:** retrieval finds the right docs page in the top 5 for 34 of 35 test queries; on 15 end-to-end questions, 15/15 completed with faithfulness 1.00 (LLM judge, claim by claim), and the list answers I can check against the catalog are all correct. The catalog tool, tested on its own, returns exactly the right models in 12 of 12 checks, and a first answer-key check of the docs answers passes 7 of 8 (it found one answer that was faithful but wrong). See [Evaluation](#evaluation) for what these do and do not measure.

**Example question:** *"What precision does Nemotron 3 Ultra 550B support?"*
The agent looks the model up in the catalog and answers from that row: BF16 and NVFP4 (NVFP4 only for the NVL72 variant). For questions that also need the documentation, such as *"Which precisions does Llama 3.1 8B Instruct support, and how do I select a specific model profile?"*, it calls both tools and lists its sources.

![Omni chat: a catalog question with the agent's reasoning step and answer, and the model catalog chart in the sidebar](docs/omni_demo.png)

*The Streamlit chat. The sidebar chart and the answer both come from the catalog generated from NVIDIA's Support Matrix.*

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
4. `build_catalog.py` parses NVIDIA's Support Matrix page (already saved by `ingest.py`) into one row per model: 33 models with their supported precisions, LoRA support, GPU counts offered (tensor-parallel sizes), smallest GPU count listed and verified GPUs. `load_catalog.py` loads that CSV into Postgres. Nothing in the catalog is typed by hand.

**Hybrid retrieval** (`retrieve.py`): semantic search (pgvector cosine distance, with the page title embedded alongside each chunk) plus keyword search (Postgres full-text search over title and text, matching any of the query's words). The two result lists are merged with reciprocal rank fusion: a chunk earns 1/(60 + rank) from each list it appears in, and the top 5 by total are returned. Keyword search catches exact terms such as model and flag names that embeddings can blur.

**Agent** (`agent.py`): automatic function calling is switched off and the loop runs step by step: generate, check for tool calls, run the tools, feed results back, repeat (max 5 turns). Two tools: `search_documentation` and `query_model_catalog`. The system instruction forces the catalog tool for any question that names a model, GPU, GPU count, LoRA or precision. Each response returns the answer, sources and the list of reasoning steps. The loop is implemented explicitly rather than through the SDK's automatic function calling, so every step can be seen and logged.

**Logging** (`trajectory_log.py`): the API appends one JSON line per question (tool calls with arguments, tool results, sources, answer, duration) to a local, git-ignored file, as raw material for debugging, new test questions or a fine-tuning dataset.

## Evaluation

Three kinds of test. Each one covers both tools, docs search and the catalog:

| What is tested | Docs search | Catalog |
|---|---|---|
| **1. Retrieval:** did the tool bring back the right thing? | 34 of 35 (`eval_retrieval_docs.py`) | 12 of 12 (`eval_retrieval_catalog.py`) |
| **2. Faithfulness:** does the answer stick to what the tools returned? | 1.00 on 15 questions, both tools together (`evaluate.py`) | |
| **3. Correctness:** is the final answer right? | 7 of 8 (`eval_correctness_docs.py`) | 10 of 10 (`eval_correctness_catalog.py`) |

Retrieval and correctness use no LLM, so they give the same result on every run. The catalog retrieval check and the docs correctness check were added on Dec 11, 2026.

### 1. Retrieval: did the tool bring back the right thing?

**Docs search.** `src/eval_retrieval_docs.py` runs 35 queries, each paired with the docs page that should answer it (`retrieval_questions.json`), and checks whether a chunk from that page is in the top 5. No LLM is involved, so the result is the same on every run.

| Search | Right page in top 5 | Right page ranked first | MRR |
|---|---|---|---|
| Original merge (sort both lists by raw score) | 28/35 (80%) | 11/35 | 0.50 |
| Reciprocal rank fusion | 34/35 (97%) | 26/35 | 0.84 |
| Reciprocal rank fusion + page title in the embedding | 34/35 (97%) | 28/35 | 0.87 |

The original merge sorted cosine similarities and full-text ranks together although they are on different scales, so keyword matches were almost always outvoted. Caveat: I wrote the 35 queries knowing the page names, so the absolute numbers are probably generous; the comparison between methods is fair because all three faced the same queries.

**Catalog.** `src/eval_retrieval_catalog.py` calls the catalog tool directly with 12 fixed sets of filters (by name, GPU, precision, GPU count, combinations, the empty-and-zero filters from the old bug, and a model that does not exist) and compares the models it returns with the ones worked out from the CSV in plain Python. Result: **12 of 12**. When an answer is wrong, this shows whether the tool or the LLM made the mistake.

### 2. Faithfulness: does the answer stick to what the tools returned?

15 questions across three types: 5 catalog-only, 5 docs-only, 5 compound (need both tools). Run with `src/evaluate.py`.

**Metric: faithfulness, scored claim by claim.** A Gemini judge lists every factual claim in an answer and marks each one supported or not by the text the agent retrieved; the score is supported claims divided by all claims (the method RAGAS uses; RAGAS itself failed to import with my dependency versions). The judge runs at temperature 0 and prints each unsupported claim, so every lost point can be traced to a sentence.

**Current result (Dec 3, 2026): 15/15 completed, faithfulness 1.00**, on 62 pages / 353 chunks, the 33-model catalog built from the Support Matrix, the rank-fusion search and SQL filters in the catalog tool.

Every run on these 15 questions, in order (each is a single run after the change named):

| Change | Faithfulness | List answers checked against the catalog |
|---|---|---|
| New catalog, original search | 0.96 | 5 of 6 correct |
| Rank-fusion search | 0.99 | 5 of 7 correct |
| SQL filters added to the catalog tool | 0.99 | 2 of the 4 answers checked were wrong (a bug in the new filters) |
| Filter bug fixed | 1.00 | 7 of 7 correct |

What each step showed:
- **Rank fusion.** "How do I deploy NIM on Run:ai?": before, the Run:ai page was not retrieved and the agent stretched KServe material to fit; after, the page is retrieved and the answer follows it.
- **SQL filters.** With filters only for model name and GPU, questions like "which models support FP8?" made the LLM pick rows out of all 33 itself, and it slipped (13 of 15 in one run, 19 models where 1 was right in another). The tool now filters by precision and GPU count in SQL and returns only the matching rows.
- **The filter bug.** The first version of those filters returned nothing for two questions, so the agent told the user that no models are verified on the L40S GPU (18 are). The cause, visible once the evaluation recorded tool arguments: the LLM filled unused filters with `0` and empty strings. The tool now treats those as "no filter". **That broken run still scored 0.99 on faithfulness**; only the check against the catalog caught it.

**Earlier runs** (older test questions and the hand-typed catalog, so not comparable with the current result):

| Run | Knowledge base | Catalog | Agent prompt | Judge | Completed | Faithfulness |
|---|---|---|---|---|---|---|
| Aug 2026 | 51 pages, 211 chunks | 8 hand-typed models | original | single score | 15/15 | 0.93 |
| Nov 26, 2026 | 62 pages, 373 chunks | 8 hand-typed models | original | single score | 15/15 | 0.89 |
| same answers, re-scored | 62 pages, 373 chunks | 8 hand-typed models | original | claim by claim | 15/15 | 0.92 |
| Nov 26, 2026 | 62 pages, 373 chunks | 8 hand-typed models | with grounding rules | claim by claim | 15/15 | 1.00 |

How to read this:
- The claim-by-claim judge showed where points were lost: the agent was adding general knowledge that the tools had not returned. Grounding rules in the system prompt (state only what the tools returned; say so when the docs do not cover something) removed those claims.
- **The Nov 26 run that scored 1.00 was faithful to wrong data.** One of its answers said Nemotron 3 Ultra 550B supports FP8, because the hand-typed catalog said so; NVIDIA's Support Matrix says BF16 and NVFP4. That is why the catalog was rebuilt and the catalog questions rewritten.

### 3. Correctness: is the final answer right?

**Catalog answers.** `src/eval_correctness_catalog.py` checks answers against the catalog: it computes the expected answer from the catalog for the 10 questions that have one and compares it with what the agent said, with no LLM involved. Current run: **10 of 10 correct**. (The rows in the run table under Faithfulness were checked by hand on fewer answers.) Seven of those checks in detail:

| Question | Expected (from the catalog) | Agent's answer |
|---|---|---|
| Precisions for Nemotron 3 Ultra 550B | BF16, NVFP4 | correct |
| Smallest GPU count listed for Nemotron 3 Ultra 550B | 2 | correct |
| GPUs Llama 3.3 70B Instruct is verified on | 15 GPUs | all 15 |
| Models verified on A10G | 8 models | all 8, no extras |
| Models verified on L40S | 18 models | all 18, no extras |
| Models supporting FP8 | 15 models | all 15, no extras |
| Models needing at least 8 GPUs | 1 model | correct |

**Docs answers.** `src/eval_correctness_docs.py` checks docs answers against `docs_answer_key.json`: for each question, a few key facts from the docs page that the answer must contain, and claims the page contradicts. Result on the Dec 3 answers: **7 of 8**. The miss is "What are the system prerequisites for deploying NIM?": the answer says an NGC Personal API key is required, while the Prerequisites page says it is not required for most NIMs. The search had returned an FAQ chunk that says to use a key, not that section, so **the answer scored 1.00 on faithfulness and is still wrong**. It is not fixed yet.

Caveats for the docs check: the answer key was written after the answers were known, so 7 of 8 is a first version and not a strict test. It checks that key facts are present and one known wrong claim is absent; it does not prove every sentence. The docs parts of two compound questions ("what does that mean for deployment", "simplest way to deploy") are left out because they have no single checkable answer.

**Limitations:**
- Faithfulness measures whether the agent sticks to its sources, not whether the answer is right or answers the question asked. The catalog correctness script covers only answers that can be computed from the catalog; the docs answer check is a small first version (see above).
- The judge is Gemini scoring Gemini, and it makes mistakes.
- 15 questions is a small set, and answers vary from run to run.

## What went wrong and what I fixed

- **Routing bug.** The agent was answering model/GPU questions from documentation only and skipping the catalog tool. The evaluation exposed it; I tightened the system instruction so model-specific questions always call the catalog first.
- **Self-correction.** When a search for "Llama-3-70B" returned nothing, the agent retried with "Llama" on its own and found the row.
- **Upstream instability.** Gemini returned 503s, request timeouts and a model deprecation (twice). I added a 45-second timeout, automatic retries (after a pause) in the evaluation runner and inside the agent, a reusable `diagnose.py` that tests Postgres, embeddings and Gemini independently, and migrated models (now `gemini-3.1-flash-lite`).
- **Evaluation bug.** An earlier run saved error messages as if they were answers, which corrupted the scores. I changed the runner to score only successful answers and to report completion rate separately.
- **LLM doing a database's job.** List questions about precision or GPU count were answered by the LLM filtering 33 catalog rows itself, with errors. I moved that filtering into SQL, then fixed a bug where the LLM's zero and empty filter values matched nothing. The evaluation now records every tool call with its arguments.
- **Wrong catalog data.** The first catalog was 8 models typed by hand. Reading NVIDIA's Support Matrix showed it was wrong in places (for example the precision of Nemotron 3 Ultra 550B) and that its VRAM figures had no source. I replaced it with `build_catalog.py`, which generates the catalog from the Support Matrix, and made model-name matching ignore hyphens and spaces.
- **Site boilerplate in every page.** Each Markdown page started with a list of documentation versions, which ended up at the top of the first chunk of every page. Ingestion now starts each page at its title.

## Knowledge-base audit (Nov 2026)

I wrote `src/audit_ingest.py` to check whether Omni holds everything in the docs. It compares the saved pages with the docs' own Markdown copy of each page, then checks the chunks and the database.

| | Before | After |
|---|---|---|
| Pages | 51 saved, covering 50 of the 62 pages in the live index (12 missing; 1 saved page since removed upstream) | 62 of 62 |
| Pages with under 90% of the live page's words | 47 of 48 compared | not recorded here; run `audit_ingest.py` for the current figure |
| Chunks | 211 | 373 (353 after the site boilerplate was stripped in Dec 2026) |
| Database vs chunk file | match, no stale rows | match, no stale rows |

The "before" gap has two causes that this check cannot separate: the docs had changed since my August scrape (a new version and site format), and the first scraper parsed HTML and flattened tables and code. The fix covers both: ingestion now reads the official page index and downloads the Markdown copies, and the vector table was rebuilt from scratch. The audit is a word-overlap heuristic, not proof; it does not check images.

## Known issues

- **Catalog scope.** The catalog covers the 33 model-specific NIMs in the Support Matrix, not the models validated for model-free NIM or the legacy 1.x list. It has no VRAM figures, because the Support Matrix does not publish them per model. "Smallest GPU count listed" is the smallest tensor-parallel size in the tables, not a guarantee for every GPU.
- **Refusal is incomplete.** Grounding rules stopped the agent from adding outside knowledge, but it still does not always say when a term in the question is missing from the docs or catalog.
- **One docs answer is wrong.** The prerequisites answer says an NGC Personal API key is required; the docs say it is not required for most NIMs. Found by `eval_correctness_docs.py`, not fixed yet.
- **The docs answer check is a first version.** It covers 8 questions with a short answer key written after the answers were known. The catalog check (`eval_correctness_catalog.py`, 10 questions) computes its expected answers and is exact.
- **Chunking is by line and word count,** not by heading. Very long single lines (wide table rows) can exceed the target size.
- **Upstream flakiness.** The Gemini free tier times out at busy hours; the evaluation retries.

## Run with Docker

Requires Docker and a Gemini API key. Create a `.env` file in the project root (it is git-ignored) with `GEMINI_API_KEY=your_key_here`, then:

```bash
docker compose up --build
```

This starts three containers: Postgres with pgvector (`db`), the FastAPI backend (`api`, port 8000) and the Streamlit chat (`ui`, http://localhost:8501). If port 8000 is taken, use `OMNI_PORT=8001 docker compose up --build`.

On a fresh database, load the data once. The documentation text is not stored in this repo, so this downloads it from NVIDIA's site first:

```bash
docker compose run --rm api sh -c "python ingest.py && python chunk.py && python embed.py && python load_catalog.py"
```

## Run locally

Requires Python 3.12, Docker and a Gemini API key.

```bash
git clone https://github.com/Rahulkulkarni2002/OMNI.git && cd OMNI
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

docker compose up -d db     # database only: pgvector/pgvector:pg16 as container "omni_db"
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
python build_catalog.py      # model catalog from the Support Matrix page
python audit_ingest.py --db  # optional: verify pages, content and database against the live docs
python load_catalog.py
python diagnose.py          # checks Postgres, embeddings and Gemini
python eval_retrieval_docs.py    # optional: retrieval hit rate, no LLM needed
python evaluate.py          # optional: end-to-end faithfulness (calls Gemini)
python eval_correctness_catalog.py  # optional: checks those answers against the catalog
python eval_correctness_docs.py  # optional: checks the docs answers against the answer key
python eval_retrieval_catalog.py # optional: checks the catalog tool on its own, no LLM needed
python main.py              # terminal 1: API on :8000
streamlit run app.py        # terminal 2: UI on :8501
```

If port 8000 is taken, run `OMNI_PORT=8001 python main.py` and `OMNI_API_URL=http://localhost:8001/ask streamlit run app.py`.

The Docker container stops when the machine sleeps; restart it with `docker start omni_db`.

## License

Copyright (c) 2026 Rahul Kulkarni. All rights reserved.

This code is published for viewing and evaluation only (for example by
recruiters and hiring managers). No permission is granted to copy, modify,
distribute or use it, in whole or in part, without the author's written
permission.

## NVIDIA documentation and trademarks

Omni is an independent, personal learning project. It is not affiliated with, sponsored by or endorsed by NVIDIA.

NVIDIA's documentation text is not stored in this repo. `ingest.py` downloads it from NVIDIA's public NIM documentation (https://docs.nvidia.com/nim/) to your own machine when you run it. `data/model_catalog/` holds a small table of facts (model names, precisions, GPU counts, verified GPUs) extracted from NVIDIA's Support Matrix page. The documentation belongs to NVIDIA; the copyright notice above covers my code only. NVIDIA, NIM and the model and product names mentioned are trademarks of their respective owners.

Omni's copy of the documentation can be out of date. For anything that matters, use NVIDIA's own documentation.
