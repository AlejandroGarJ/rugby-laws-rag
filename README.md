# rugby-laws-rag

Ask the Laws of Rugby Union in English or Spanish and get a short answer that
cites the exact law, e.g. *"10 minutes [9.29]"*, with the clause shown next to
it. Retrieval-augmented generation (RAG) over the 2026 World Rugby law book,
built on PostgreSQL + pgvector, and measured with a benchmark of 65 questions.

What makes it more than "embed a PDF and ask an LLM":

- **The law book's structure drives the pipeline.** A purpose-built parser
  turns the PDF into 569 citable clauses (laws, definitions, and the sevens,
  under-19, 10s and Game-on variations) using the page layout, instead of
  cutting the text every N characters. Citations are the references a referee
  would use (`9.13`, `Definitions: 50:22`, `Sevens 5.1`).
- **Hybrid search in one database.** Vector search (pgvector) and keyword
  search (PostgreSQL full-text) run side by side on the same table and are
  merged with Reciprocal Rank Fusion. No separate vector database.
- **Measured, not assumed.** Every design choice (chunking strategy,
  embedding model, retrieval mode, query rewriting) is compared on the same
  benchmark: Hit@k and MRR for retrieval; correctness, faithfulness, citation
  accuracy and abstention for the answers.
- **Grounded answers.** The model answers only from the retrieved clauses,
  cites every statement, and says so when the law book doesn't cover the
  question. Citations are checked against what was actually retrieved.
- **Free to run.** Embeddings run locally on CPU (fastembed / ONNX), the LLM
  is Groq's free tier (or Ollama, or Claude), and it deploys on free plans
  (Render + Neon).

## How it works

```mermaid
flowchart LR
    PDF[Law book PDF] --> P[Parser<br/>569 clauses] --> C[Chunker] --> E[Embeddings<br/>multilingual-e5]
    E --> DB[(PostgreSQL<br/>pgvector + tsvector)]
    Q[Question<br/>EN or ES] --> V[Vector search] & K[Keyword search]
    DB --> V & K
    V & K --> F[RRF fusion<br/>top 6 chunks] --> L[LLM<br/>answer + citations] --> A[Answer]
```

1. **Parse.** Every page of the PDF ends with a footer ("LAWS OF THE GAME
   RUGBY UNION 2026 57") and a running header ("LAW 9 Foul play"), which give
   the page number and the law of every line. Upper-case lines are headings,
   numbered lines are clauses (numbering restarts in every law, which is how
   clause 9.13 gets its name). Diagram labels are dropped: in the PDF text,
   wrapped prose lines keep a trailing space and diagram labels don't.
2. **Chunk.** The default strategy groups the clauses under one heading
   (e.g. all of "Obstruction") into a chunk of up to ~300 words, and puts the
   breadcrumb (`Law 9 · Foul play › Obstruction`) in front of the text before
   embedding it: "a player must not..." alone doesn't say what it's about.
3. **Embed and store.** `multilingual-e5-small` (int8-quantized ONNX, 384
   dimensions) embeds every chunk. The vectors, the text and a generated
   `tsvector` column live in one PostgreSQL table.
4. **Retrieve.** The question goes through both searches; their rankings are
   fused with RRF, `score = Σ 1 / (60 + rank)`, which needs no score
   normalisation between cosine similarity and `ts_rank`.
5. **Generate.** The top 6 chunks go to the LLM with strict rules: use only
   the excerpts, cite each statement, answer in the question's language,
   reply with a fixed marker when the excerpts don't contain the answer.

## Design decisions

**Why PostgreSQL + pgvector instead of a vector database?** The corpus is a
few hundred chunks. Postgres already gives keyword search, filters and
transactions next to the vectors, and the free Neon plan hosts it. An exact
vector scan over this size takes a few milliseconds, so there is no ANN index;
HNSW is the next step if the corpus grows by orders of magnitude.

**Why hybrid search?** Embeddings match meaning ("can I keep holding the ball
after being tackled?") but are weak on exact tokens ("50:22", "TMO", a law
number). Full-text search is the opposite, and it can't match a Spanish
question to English text. Fusing both covers each one's blind spot; the
benchmark shows by how much.

**Why parse by structure?** Answers must cite a clause, and the benchmark
checks the cited clause. That only works if chunks know which clauses they
contain. It also keeps a rule and its sanction ("Sanction: Penalty.") in the
same chunk.

**Questions in Spanish over an English law book.** The embedding model is
multilingual, so a Spanish question lands near the English clause. The LLM
answers in the language of the question. Optionally, the LLM first rewrites
the question as an English search query in official terminology
(`--rewrite`), which also helps keyword search; the benchmark measures the
gain against the extra call.

**Copyright.** The Laws of the Game are © World Rugby. The PDF is downloaded
at build time from World Rugby's site and never committed here; the demo
quotes short clauses with a link to the official page.

## Benchmark

`eval/dataset.yaml` has 65 hand-written questions: 39 in English and 18 in
Spanish with the clause(s) that answer them and a reference answer, plus 8
questions the law book doesn't cover (World Cup winners, rugby league,
football offside...). The PDF and the models are downloaded by the
[Benchmark workflow](.github/workflows/eval.yml), which runs on every change.

Retrieval metrics: **Hit@k**, the share of questions where a chunk containing
the right clause is in the top k, and **MRR@10**, the mean of 1/rank of the
first right chunk (rewards ranking it first).

<!-- RESULTS:retrieval -->
*Results are being produced by the first benchmark run.*
<!-- /RESULTS:retrieval -->

Answer metrics (LLM + judge): **correct** (an LLM judge compares with the
reference answer), **faithful** (every claim is supported by the retrieved
excerpts), **cites gold** (the answer cites a right clause), **abstains when
not covered**, and **false refusals**.

<!-- RESULTS:answers -->
*Pending.*
<!-- /RESULTS:answers -->

## Run it

Requirements: Python 3.11+, Docker (for PostgreSQL), and either a free
[Groq API key](https://console.groq.com/keys), [Ollama](https://ollama.com),
or an Anthropic API key.

```bash
docker compose up -d --wait db          # PostgreSQL 16 + pgvector on port 5434
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env                    # add OPENAI_API_KEY (Groq) or pick another LLM

rugby-rag download                      # the official PDF, into data/
rugby-rag ingest                        # parse, chunk, embed, store (~1 min on CPU)
rugby-rag ask "¿Cuánto dura una tarjeta amarilla?" --show-context

uvicorn rugby_rag.api:app --reload      # API on :8000
cd web && npm ci && npm start           # web on :4200
```

Benchmark:

```bash
rugby-rag ingest --strategy all --embedding-model hash   # add more collections to compare
rugby-rag eval retrieval                 # every collection x hybrid/vector/keyword
rugby-rag eval answers --pause 2         # LLM answers + LLM judge
```

Tests: `pytest -m "not db"` (no database), `pytest -m db` (needs `DATABASE_URL`).

## Deploy for free

- **Database:** a [Neon](https://neon.tech) project (pgvector is available
  there). Copy its connection string.
- **App:** on [Render](https://render.com), *New > Blueprint* and pick this
  repository; `render.yaml` describes a single free web service (Docker image
  with the API and the web). Fill in `DATABASE_URL` (Neon) and
  `OPENAI_API_KEY` (Groq). On first start the container downloads the law book
  and indexes it; afterwards that step is skipped.
- The demo is limited to 10 questions per hour per visitor
  (`RATE_LIMIT_PER_HOUR`) to stay within Groq's free quota.

## Project layout

```text
src/rugby_rag/
  parse.py        PDF -> clauses (layout-aware)
  chunking.py     clauses -> chunks: law | clause | fixed
  embeddings.py   fastembed models + a hashing baseline
  store.py        PostgreSQL: pgvector + full-text search
  retrieval.py    vector, keyword, hybrid (RRF)
  rag.py          prompt, generation, citation checking, abstention
  llm.py          Groq / OpenAI-compatible, Ollama, Anthropic
  evaluation.py   retrieval and answer metrics, LLM judge
  api.py          FastAPI (+ serves the Angular build)
  cli.py          rugby-rag download | ingest | ask | eval | clauses
eval/dataset.yaml benchmark questions
web/              Angular interface
```

## License

Code: MIT. The Laws of the Game are © World Rugby and are not part of this
repository.
