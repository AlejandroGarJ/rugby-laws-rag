# rugby-laws-rag

Ask the Laws of Rugby Union in English or Spanish and get a short answer that
cites the exact law, e.g. *"10 minutes [9.29]"*, with the clause shown next to
it. Retrieval-augmented generation (RAG) over the 2026 World Rugby law book,
built on PostgreSQL + pgvector, and measured with a benchmark of 65 questions.

**Live demo: [rugby-laws-rag.onrender.com](https://rugby-laws-rag.onrender.com/)**
(free plan: kept awake on weekdays 08:00-22:00 Madrid time; outside those
hours the first request wakes the server up, which takes about a minute;
10 questions per hour per visitor).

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
question to English text. Fusing both covers each one's blind spot. The
benchmark shows it only pays off once the query is in English (see below).

**Why parse by structure?** Answers must cite a clause, and the benchmark
checks the cited clause. That only works if chunks know which clauses they
contain. It also keeps a rule and its sanction ("Sanction: Penalty.") in the
same chunk.

**Questions in Spanish over an English law book.** The embedding model is
multilingual, so a Spanish question lands near the English clause. The LLM
answers in the language of the question. By default the LLM also rewrites
the question as an English search query in official terminology, and both
queries are searched (`REWRITE_QUERY`, `--no-rewrite` to turn it off). The
benchmark measures the gain against the extra call.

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
A selection from the full grid (3 chunking strategies × 4 embedding models ×
vector / keyword / hybrid × with and without query rewriting, 57 answerable
questions; the full table is in each Benchmark run's summary). "Rewrite" asks
the LLM to turn the question into a short English search query;
"original + rewrite" searches with both and fuses the rankings with RRF.

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Hit@5 EN | Hit@5 ES | Words in top 5 |
|---|---|---|---|---|---|---|---|
| Baseline: bag-of-words hash, clause chunks, vector | 12% | 23% | 26% | 0.18 | 36% | 6% | 205 |
| Keyword only (Postgres FTS), law chunks | 32% | 54% | 54% | 0.43 | 69% | 22% | 993 |
| e5-small, clause chunks, vector | 63% | 79% | 86% | 0.72 | **97%** | 61% | 250 |
| e5-small, law chunks, vector | 56% | 72% | 82% | 0.66 | 92% | 61% | 692 |
| e5-small, law chunks, hybrid | 53% | 67% | 79% | 0.62 | 95% | 44% | 881 |
| e5-small, law chunks, hybrid · rewrite | 54% | 81% | 90% | 0.69 | 87% | **94%** | 1041 |
| **e5-small, law chunks, hybrid · original + rewrite (default)** | **65%** | **86%** | 88% | **0.76** | 92% | 78% | 982 |
| e5-small fp32 (intfloat), law chunks, vector · original + rewrite | 58% | 82% | **93%** | 0.72 | 97% | 83% | 781 |
| MiniLM-L12 multilingual, law chunks, hybrid · original + rewrite | 51% | 82% | 88% | 0.67 | 87% | 89% | 898 |
| Fixed 200-word windows, e5-small, vector · original + rewrite | 60% | 81% | 93% | 0.72 | 97% | 83% | 991 |

What I took from it:

- **Embeddings are what matter.** A real multilingual model takes Hit@5 from
  26% (bag of words) to 80-86%. Keyword search alone is weak here, because
  questions use everyday words ("sin bin", "knock-on going forward") that
  differ from the law book's wording.
- **Cross-lingual retrieval works, but loses ground.** With the same index,
  Spanish questions find the right clause about 60% of the time against
  92-97% for English. Hybrid search makes Spanish *worse* (44%): full-text
  search over an English index can't match Spanish words, so it only adds
  noise to the fusion.
- **Rewriting the question into English closes that gap** (Spanish 44% → 94%)
  but costs a little on English, where the rewrite sometimes drops a detail.
  Searching with the original *and* the rewrite and fusing both gives the best
  ranking overall (Hit@1 65%, MRR 0.76). That is the default, at the cost of
  one extra, short LLM call per question.
- **Quantised int8 e5 (Xenova) ≈ fp32 e5 (intfloat)** within a few points,
  at a quarter of the size, which is what lets the demo run on Render's 512 MB.
- **Chunking is a trade-off.** One chunk per clause ranks best in English
  (Hit@5 97%) with the smallest context, but a single clause often lacks the
  heading that gives it meaning; law-section chunks carry that context, so the
  LLM sees the rule together with its sanction and exceptions, for ~3× the
  words in the prompt. I chose them for the answers.
<!-- /RESULTS:retrieval -->

Answer metrics (LLM + judge): **correct** (an LLM judge compares with the
reference answer), **faithful** (every claim is supported by the retrieved
excerpts), **cites gold** (the answer cites a right clause), **abstains when
not covered**, and **false refusals**.

<!-- RESULTS:answers -->
Default configuration (law chunks, hybrid, original + rewritten query, top 6),
answers by `openai/gpt-oss-120b`, rewrite and judge by `openai/gpt-oss-20b`,
all on Groq's free tier. The free tier allows ~200K tokens a day per model,
so the 65 questions ran over two days (`--offset`).

| Metric | All | English (39) | Spanish (18) |
|---|---|---|---|
| Correct (judge agrees with the reference answer) | **86%** (49/57) | 92% | 72% |
| Right clause among the retrieved excerpts | 86% | 92% | 72% |
| Cites a right clause | 84% | | |
| Faithful (every claim supported by the excerpts) | **98%** (49/50 graded) | | |
| False refusals | 12% (7/57) | | |
| Abstains when the law book doesn't cover it | **88%** (7/8) | | |
| Median latency (rewrite + search + answer) | ~9 s | | |

Reading the failures one by one:

- **7 of the 8 wrong answers are retrieval misses.** The right clause was not
  among the excerpts and the model said the laws provided didn't cover it,
  instead of answering from memory (ball weight in both languages, ball
  pressure, the hooker in the lineout/scrum, the sanction for an intentional
  knock-on and the time to form a scrum in Spanish). A refusal is the right
  failure mode for a rules assistant, and it points at what to improve next:
  retrieval for Spanish rugby jargon (*melé*, *avant*, *talonador*).
- **1 generation error:** asked in Spanish for the value of a *penalty try*,
  the model answered with the value of a penalty goal (3 instead of 7), with
  the right clause in front of it.
- **1 abstention miss:** "what is offside in football?" got an answer about
  offside in rugby, with real citations. Faithful to the excerpts, but not
  what was asked.

Every claim in the graded answers but one is supported by the excerpts, and
citations point to clauses that were actually retrieved (7 invalid citations
in 65 answers, mostly a variation clause cited by its standard number).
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

With Neon instead of Docker: `npm ci` installs the Neon config (`neon.ts`),
then `neon link` writes the branch's `DATABASE_URL` (pooled, for the app) and
`DATABASE_URL_UNPOOLED` (direct, for `rugby-rag ingest`) to `.env.local`,
which the app reads after `.env`. `neon checkout <branch> --create` switches
to a fresh copy-on-write branch to try a change without touching production.

## Deploy for free

- **Database:** a [Neon](https://neon.tech) project (pgvector is available
  there). Copy its pooled connection string (`DATABASE_URL` in `.env.local`).
- **App:** on [Render](https://render.com), *New > Blueprint* and pick this
  repository; `render.yaml` describes a single free web service (Docker image
  with the API and the web). Fill in `DATABASE_URL` (Neon) and
  `OPENAI_API_KEY` (Groq). On first start the container downloads the law book
  and indexes it; afterwards that step is skipped. Optionally add
  `DATABASE_URL_UNPOOLED` so that step uses Neon's direct connection.
- The demo is limited to 10 questions per hour per visitor
  (`RATE_LIMIT_PER_HOUR`) to stay within Groq's free quota.
- Groq's free plan gives each model its own daily quota (about 200K tokens on
  gpt-oss), so the work is spread: `gpt-oss-120b` writes the answers with
  `reasoning_effort: low`, the smaller `gpt-oss-20b` rewrites the question
  (`REWRITE_MODEL`) and judges the benchmark, repeated questions are answered
  from an in-memory cache, and if the answer model's quota runs out,
  `LLM_FALLBACK_MODEL` answers instead of an error.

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
