# docqa

Retrieval-augmented question answering tends to fail quietly. It answers fluently from
passages that never mention the subject, and its quality drifts when someone retunes chunking,
ranking or a prompt without measuring the result. docqa is a small FastAPI service built
around both problems: it answers only from its documents, cites every sentence, says "I don't
know" when the documents do not cover the question, and runs an evaluation set on every commit
that fails the build when answer quality drops.

It ships with twelve Python Enhancement Proposals (PEP 8, PEP 484, PEP 634 and others) as
sample data, so you can ask it things like "how do I give a dataclass field a mutable
default?" and get an answer with a pointer to the passage it came from. Point it at any
folder of Markdown, reStructuredText or plain text files and it works the same way.

```text
$ docqa ask "Which quotes should be used around docstrings?"
{
  "answer": "For consistency, always use \"\"\"triple double quotes\"\"\" around docstrings. [1]",
  "abstained": false,
  "grounded": true,
  "citations": [{"marker": 1, "doc_id": "pep-0257", "section": "What is a Docstring?", ...}],
  "coverage": 0.8477,
  ...
}

$ docqa ask "What is the capital of Australia?"
{ "answer": "I don't know based on the provided documents.", "abstained": true, ... }
```

## Design

```text
question
   |
   v
retrieve candidates (BM25 + LSA, fused with reciprocal rank fusion)
   |
   v
optional: rerank the top 10 with a cross-encoder, keep the top k
   |
   v
answer check: reranker score above threshold (if reranking), else the passages
contain the question's rare terms? -- no --> "I don't know"
   | yes
   v
generator writes an answer with [n] citations (extractive, Claude or Ollama)
   |
   v
verify citations against the passages it was given --> answer, citations, grounded flag
```

`QAService` in `src/docqa/service.py` owns that pipeline. The HTTP API, the CLI and the
evaluation harness all call the same service object, so the numbers the evaluation reports
describe the code the API runs. Retrieval, embeddings, reranking and generation each sit
behind a `typing.Protocol` with one or two methods. [docs/architecture.md](docs/architecture.md)
has the component diagram and short decision records.

The trade-offs I chose on purpose:

The default stack (BM25, an LSA embedder in plain numpy, and an extractive generator that
quotes sentences) needs no API key, no model download and no network. Tests and CI stay
hermetic and the evaluation is reproducible anywhere. The price is that the default cannot
synthesize an answer from two passages; Claude (through the official Anthropic SDK) and local
models served by Ollama plug in behind the same `Generator` interface for that.

Hybrid retrieval fuses BM25 and LSA by rank, not by score, so BM25's unbounded scores and
cosine similarities never have to share a scale.

The service decides whether to answer before it calls a generator, then checks every citation
marker after. Refusing early is cheaper with a paid model and avoids answers built on
irrelevant passages. The word-coverage check it uses by default also refuses questions phrased
differently from the documents, which is the problem the optional cross-encoder reranker
addresses: with reranking on, the reranker's score decides instead. Reranking stays off by
default because it costs 0.3 to 0.5 seconds per question on a CI runner, against 1 to 2 ms
without it.

## Testing and evaluation

The 219 tests need no network and no keys. The Anthropic and Ollama adapters run against a fake
SDK client and `httpx.MockTransport`, and the reranker against a fake encoder, so CI checks
request shape, refusal handling and error mapping offline. On Python 3.12 and 3.13, CI runs
`ruff format --check`, `ruff check`, `mypy --strict`, pytest with coverage (98% of the
package), and then the evaluation gate.

`tests/test_injection.py` covers prompt injection with fake generators. A question that
carries instructions but nothing the documents cover is refused before any model sees it, and
a model that obeys an instruction planted in a document (cite a passage it was not given, add
uncited claims) gets its answer marked `grounded: false`. Neither check can tell whether a
cited sentence is true.

The `audit` workflow (`.github/workflows/audit.yml`) runs `pip-audit` against every locked
package, extras and dev tools included, on each push, each pull request and weekly, and fails
on any known vulnerability. One advisory is ignored there with the reason written next to it.
Dependabot opens the update pull requests.

The gate is `docqa eval --gate`. It runs `data/eval/golden.jsonl` (30 answerable questions and
7 the corpus cannot answer) through the real service with the default hybrid retriever, and
fails the build if any metric falls below its floor in `data/eval/thresholds.json`:

| metric | floor | current |
|---|---|---|
| recall@k (k = 4) | 0.90 | 0.967 |
| mean reciprocal rank | 0.90 | 0.967 |
| keyword recall | 0.65 | 0.733 |
| citation precision | 0.90 | 0.976 |
| abstention accuracy | 0.95 | 1.000 |

The same job then runs `data/eval/heldout.jsonl` and reports it without gating. It asks 37
new questions about the same documents (section 2 explains why it exists and what it shows).
It also runs `docqa crossval`, which cross-validates the word-coverage answer threshold on the
golden set and reports the held-out folds, also without gating.

A second job runs the real cross-encoder. It refits the answer threshold on
`data/eval/calibration.jsonl`, a set the reported numbers never use, gates the reranked
pipeline on the same floors, and reports a harder set of reworded questions
(`data/eval/hard.jsonl`) and the held-out set without gating them. A third job builds the
Docker image and fails unless `/health` responds within about 90 seconds and `/ask` answers a
sample question with a grounded, cited answer. Per-question reports
are uploaded as CI artifacts.

### Scoring Claude

Every job above uses the extractive generator, so none of them costs anything. The Claude
generator has its own workflow, `.github/workflows/score-claude.yml`, which only runs when
started by hand because each question that reaches Claude is a paid API call. It needs an
`ANTHROPIC_API_KEY` repository secret and stops before installing anything if the secret is
missing. Start it from the Actions tab or with:

```bash
gh workflow run score-claude.yml -f cases=golden          # or heldout, hard
gh workflow run score-claude.yml -f model=<model id>      # blank uses the default in config.py
```

It runs `docqa eval --retriever hybrid` with `DOCQA_GENERATOR=anthropic` on the chosen set,
writes the summary table to the run's summary page, and uploads the per-question report as
the `claude-report-<set>` artifact. It also prints each answerable question's answer to the
run log as one JSON line, so the answers can be read without downloading the artifact. It
reports and never gates. The service refuses some questions before calling a generator
(section 3), so 30 of the 37 golden questions reach Claude; the 7 the corpus cannot answer
are refused first.

Results from the first run, on December 12, 2026 (golden set, hybrid retriever, the default
model in `config.py` at commit `208393c`), next to the extractive baseline (section 2's hybrid
row, with latency from section 4):

| generator | R@1 | R@k | MRR | keyword recall | citation precision | abstention accuracy | refused answerable | p50 latency |
|---|---|---|---|---|---|---|---|---|
| extractive | 0.967 | 0.967 | 0.967 | 0.733 | 0.976 | 1.000 | 0 of 30 | 1 to 2 ms |
| Claude | 0.967 | 0.967 | 0.967 | 0.856 | 0.980 | 0.973 | 1 of 30 | 1.6 s |

Retrieval is identical in both rows because the generator never touches it. Claude raises
keyword recall from 0.733 to 0.856 and holds citation precision (0.976 to 0.980). It declined 1 of the
30 answerable questions, which costs one case of abstention accuracy (0.973, still above the
0.95 floor). The coverage check refused all 7 unanswerable questions before Claude saw them,
so this run says nothing about whether Claude would refuse them on its own. With 30
answerable questions, one answer moves keyword recall by up to about three points, and this is one
run. The generator also turns on the API's server-side fallback, so a question the requested
model declines may be answered by a fallback model; the summary names only the model
requested.

### Grading answers with an LLM judge

Keyword recall counts an answer as wrong when it says the right thing in other words. A judge
reads the question, a reference answer, and the service's answer, and labels
the answer `correct` (1.0), `partially_correct` (0.5) or `incorrect` (0.0) with a one-sentence
reason. `Judge` in `src/docqa/eval/judge.py` is a one-method protocol, like `Generator`.
`AnthropicJudge` asks Claude for that verdict through the official SDK with a JSON schema
for the output, `claude-sonnet-5-5` by default (`DOCQA_JUDGE_MODEL` changes it), with the same
server-side refusal fallback the generator uses. The tests use a fake judge and a fake SDK
client.

```bash
uv sync --extra anthropic
uv run docqa eval --retriever hybrid --judge anthropic    # hybrid only: a paid API call per referenced case
```

The judge runs in every pass, so the cost is one call per referenced case for each retriever
and rerank pass. `--retriever` defaults to `all` (bm25, dense and hybrid), so a plain
`docqa eval --judge anthropic` makes 3 calls per referenced case, and 6 with `--rerank both`.

Only answerable cases with a `reference` field in their JSONL line are judged, and an
answerable case the service refused scores 0 without a call. If no case in the set has a
reference, `docqa eval` says so and never builds the client. When the client is built but
finds no credentials (no `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` or SDK profile),
`docqa eval` prints that to stderr and exits with code 2 before evaluating any case.
The summary prints the mean score, how many cases were judged, and how many judge calls
failed (a refusal, an unreadable verdict or an API error); per-case labels and reasons go in
the `--json` report.

Every answerable question in `data/eval/golden.jsonl` now has a `reference`: a sentence or
two with the fact the question asks for, each checked against the PEP text. A reference
holds only what the question asks ("Limit all lines to a maximum of 79 characters", not the
72 for comments and the 99 some teams allow), because anything extra becomes a fact the
answer can be marked down for missing. The held-out, hard and calibration sets have no
references yet.

#### Checking the judge against graded answers

A judge's score is only worth reporting if it agrees with a careful reader of the same
answers. `data/eval/judge_check.jsonl` holds the 30 answers the extractive generator gave to
the golden set's answerable questions (hybrid retriever, `k = 4`), each graded against its
reference with the judge's three labels and a one-line note. An answer that gives the fact
asked for is correct, one that gives part of it is partially correct, and one that misses
it is incorrect. The answers are stored, not regenerated, so the grades stay valid when the
service changes.

The references and grades were drafted with an AI assistant and checked against the PEP
text, but no person has read all 30 grades yet. Until someone does, the check below compares
the judge with another model's reading, not with a person's.

The grades: 18 correct, 2 partially correct, 10 incorrect, a mean of 0.633. Keyword recall
on the same 30 answers is 0.733. The two disagree on 4 answers, and on every one keyword
recall gives credit the grade does not:

| case | keyword recall | grade | why |
|---|---|---|---|
| `pep8-tabs` | 1 | incorrect | says mixing is disallowed, never that spaces are preferred |
| `pep8-bare-except` | 1 | incorrect | explains the risk, never gives the two acceptable cases |
| `zen-errors` | 1 | partially correct | drops "unless explicitly silenced" |
| `match-wildcard` | 1 | partially correct | leaves out that it binds no name |

So on these answers keyword recall flatters the extractive generator. The expectation was
that Claude's answers, which paraphrase more, would make keyword matching miss in the other
direction; the section after this one tests that.

`docqa judge-check` asks the judge to grade the same 30 answers and reports how often it
gives the same label, how often it agrees on the coarser correct-or-not split, the
confusion matrix and every disagreement. It also scores keyword recall on the same answers,
counting an answer as correct when it contains every expected keyword, and lists the answers
where that call differs from the grade, so the two can be compared on one split. Keyword
recall costs nothing and is counted over the cases the judge graded, so both share a
denominator:

```bash
uv run docqa judge-check --judge anthropic --json judge-check.json   # 30 paid API calls
uv run docqa judge-check --judge anthropic --graded data/eval/judge_check_claude.jsonl  # 29
```

The `judge-check` workflow (`.github/workflows/judge-check.yml`) runs the same command by
hand from the Actions tab with the `ANTHROPIC_API_KEY` secret, like `score-claude`. Its
`graded` input picks the file: `judge_check` for these 30 extractive answers, or
`judge_check_claude` for Claude's answers (below).

First run, on December 21, 2026 (`claude-sonnet-5-5`, commit `c2ca16b`): the judge graded
all 30 answers with no failed calls, gave the same label on 29 of 30 (0.967), and made the
same correct-or-not call on all 30. Its mean score was 0.650 against the grades' 0.633.

| grade \ judge | correct | partially correct | incorrect |
|---|---|---|---|
| correct | 18 | 0 | 0 |
| partially correct | 0 | 2 | 0 |
| incorrect | 0 | 1 | 9 |

The one disagreement is `dc-frozen`, the answer that says assigning to a frozen dataclass
field raises an exception without naming `FrozenInstanceError`. The judge gave it half
credit, but its own reason says the answer "never names FrozenInstanceError, which is the
key fact the question asks for", and its prompt defines missing the key fact as incorrect.
So on this case the judge's label and its reason disagree.

Read this as a check that the judge is not far off, not as proof that it is close. Thirty
answers is a small sample, and most of them are easy calls: nearly all of the 18 correct
ones quote the fact outright, and several of the incorrect ones are about something else
entirely. The grades and the judge also both come from AI models, so a shared blind spot
would not show up as disagreement. On the correct-or-not split, keyword recall agrees with
the grades on 26 of the 30 answers (0.867); its four misses are the over-credits in the
table above.

#### Checking the judge on Claude's answers

Keyword recall should go wrong the other way on answers that put the fact in new words. To
test that, `data/eval/judge_check_claude.jsonl` holds the answers the Claude generator gave
to the same golden questions on December 26, 2026 (`score-claude` on commit `591fda5`,
hybrid retriever, `claude-opus-5-5`, the default in `config.py`), graded the same way. Claude
refused `generics-builtin`, so the file has the other 29. Refusing an answerable question
is already scored 0 by keyword recall and the judge alike, so it tells us nothing about
either. The grades were again drafted with an AI assistant against the references, and no
person has read them yet.

The grades: 28 correct, 1 partially correct (`pep8-none-compare`, which says `None` is
compared with `is` only for pattern matching and that the passages give no general rule).

`judge-check` on that file, December 26, 2026 (`claude-sonnet-5-5`, commit `3e8367d`), next
to keyword recall on the same 29 answers:

| measure | judge | keyword recall |
|---|---|---|
| same call on correct or not as the grades | 28 of 29 (0.966) | 28 of 29 (0.966) |
| same label as the grades | 28 of 29 (0.966) | n/a |
| mean score (grades: 0.983) | 0.966 | 0.931 |

The judge graded all 29 with no failed calls. The judge and keyword recall disagree with
the grades on the same answer, `walrus-form`. Claude named the `:=` operator and gave
`(total := total + tax)` as an example, but never wrote the general `NAME := expr` form the
reference gives. Keyword recall scored it 0 because the keyword is that exact string. The
judge gave half credit, with the reason that the form "is only implied". The grade says
correct, and it was a close call when it was written, so I would not count this as the
judge being wrong.

So this run does not show the judge beating keyword recall on paraphrased answers. They tie.
The reason is the answers more than the judge: Claude's answers on this set mostly reuse the
PEPs' own wording ("limiting all lines to a maximum of 79 characters", "always succeeds and
binds no name"), so the keywords are there, and only one answer moved far enough from the
source to lose its keyword. (`pep8-none-compare` also scores 0 keyword recall, but because
it leaves out `is not`, not because it rewords it.) Nearly every answer is also correct, so
this set cannot show whether the judge catches a wrong paraphrase, only whether it
under-credits right ones, which it did not except on the close call. The judge's higher mean
comes from two answers where it gives half credit and keyword recall gives zero:
`walrus-form` (graded correct) and `pep8-none-compare` (graded partially correct, which the
judge matched exactly). That is a gap of one full point across 29 answers. A fair test of
the judge on paraphrase would need answers written to avoid the source's wording, including
some that get the fact wrong.

## Running it

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras          # create .venv from the lockfile
uv run docqa serve            # API on http://127.0.0.1:8000, docs at /docs
uv run docqa eval             # score all three retrievers on the golden set
uv run docqa eval --cases data/eval/heldout.jsonl   # the same on the held-out set
uv run docqa eval --rerank both   # the same, with and without the reranker
uv run docqa calibrate        # fit the reranker's answer threshold
uv run docqa index            # build the retrieval index once and save it (see below)
uv run docqa crossval         # 5-fold cross-validation of the coverage threshold
uv run pytest                 # tests (no network, no keys)
```

Or with Docker:

```bash
docker build -t docqa .
docker run -p 8000:8000 docqa
```

The image leaves out the reranker and its ONNX runtime. Add `--extra rerank` to the two
`uv sync` lines in the Dockerfile to include it.

Configuration comes from environment variables with a `DOCQA_` prefix (see
`src/docqa/config.py`). The ones you are likely to touch:

| Variable | Default | Meaning |
|---|---|---|
| `DOCQA_CORPUS_DIR` | `data/corpus` | Folder of `.md`, `.rst` or `.txt` files to index |
| `DOCQA_RETRIEVER` | `hybrid` | `bm25`, `dense` or `hybrid` |
| `DOCQA_GENERATOR` | `extractive` | `extractive`, `anthropic` or `ollama` |
| `DOCQA_RERANKER` | `none` | `cross-encoder` reorders retrieval results (needs `uv sync --extra rerank`) |
| `DOCQA_RERANK_CANDIDATES` | `10` | How many first-stage results the reranker rescores |
| `DOCQA_RERANK_THRESHOLD` | `-0.7` | With reranking on, answer only above this reranker score; fit it with `docqa calibrate` |
| `DOCQA_ABSTAIN_THRESHOLD` | `0.5` | Minimum question coverage before the service will answer |
| `DOCQA_INDEX_DIR` | unset | Save the BM25 index and LSA matrix here and reuse them on the next start |
| `DOCQA_ANTHROPIC_MODEL` | `claude-opus-5-5` | Used when the generator is `anthropic` (reads `ANTHROPIC_API_KEY`) |
| `DOCQA_JUDGE` / `DOCQA_JUDGE_MODEL` | `none` / `claude-sonnet-5-5` | LLM judge for `docqa eval` (`anthropic` makes paid calls; reads `ANTHROPIC_API_KEY`) |
| `DOCQA_OLLAMA_URL` / `DOCQA_OLLAMA_MODEL` | `http://localhost:11434` / `llama3.2` | Used when the generator is `ollama` |
| `DOCQA_API_KEY` | unset | When set, every route but `/health` and the docs needs an `X-API-Key` header with this value |
| `DOCQA_RATE_LIMIT_PER_MINUTE` | unset | When set, each client address gets this many `/search` and `/ask` requests per rolling minute |

### Saving the index

By default the BM25 index and the LSA matrix are built in memory every time the service
starts. `docqa index` builds them once and writes them to `.cache/index` (or `--index-dir`,
or `DOCQA_INDEX_DIR`). With `DOCQA_INDEX_DIR` set, `serve`, `ask` and `eval` load the saved
files instead of rebuilding:

```bash
uv run docqa index
# bm25: built and saved to .cache/index/bm25.npz
# dense-lsa: built and saved to .cache/index/dense-lsa.npz
DOCQA_INDEX_DIR=.cache/index uv run docqa serve
```

Each file stores a SHA-256 of the chunks (ids, titles, sections and text), the build
parameters (BM25's k1 and b, `DOCQA_LSA_DIM`) and the source of the modules that tokenize and
build the index. Editing, adding or removing a document, changing chunking or the LSA
dimension, or changing the tokenizer makes the hash differ, and that component is rebuilt and
the file replaced on the next start. A missing or damaged file is rebuilt the same way. The
files are plain `.npz` arrays loaded with `allow_pickle=False`, so loading one runs no code.
The loaded objects are the same `BM25Retriever` and `DenseRetriever` classes, so everything
behind the `Retriever` protocol works unchanged, reranking included.

On the bundled corpus (502 chunks), one run in a Linux container took about 0.4 s in
`QAService.from_settings` with the index built in memory and about 0.07 s with it loaded from
disk. The saved files take about 5 MB. The corpus is still read and chunked at startup,
because the hash is computed from the chunks.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness plus corpus size and the active retriever and generator |
| `GET` | `/documents` | Indexed documents with their chunk counts |
| `POST` | `/search` | `{"query": "...", "k": 5}` returns ranked passages with scores |
| `POST` | `/ask` | `{"question": "...", "k": 4}` returns an answer, citations and flags |

FastAPI publishes the OpenAPI schema at `/openapi.json` and interactive docs at `/docs`.
Invalid input returns 422. If an LLM provider fails, the API returns 502 with the reason,
not a 500 with a stack trace. Every error body is JSON with a `detail` field, including 404s
and unexpected 500s, which return `{"detail": "internal server error"}` and log the traceback
as an `unhandled error` line.

With `DOCQA_API_KEY` set, requests without a matching `X-API-Key` header get 401 on every
route except `/health`, which stays open for load balancers and the Docker health check, and
the OpenAPI docs. `tests/test_guards.py` walks every route in the OpenAPI schema and checks
this, so a new route that skips the key fails the build. A blank `DOCQA_API_KEY` stops the
service at startup instead of quietly turning the check off. With `DOCQA_RATE_LIMIT_PER_MINUTE`
set, a client over the limit gets 429 with a `Retry-After` header before its question reaches
a generator. The count is kept in memory per process, so each worker or replica counts on its
own. Behind a reverse proxy, set uvicorn's `FORWARDED_ALLOW_IPS` to the proxy's address so
the client address is the caller's, not the proxy's. Both are off by default.

## Tracing and logs

Tracing is off by default, and nothing needs a collector to run or test. The package depends
on `opentelemetry-api`, whose default tracer records nothing. Install the `otel` extra (the
Docker image already has it) and set `DOCQA_TRACING` to switch it on:

```bash
uv sync --extra otel
DOCQA_TRACING=console uv run docqa ask "Which quotes should be used around docstrings?"
DOCQA_TRACING=otlp OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 uv run docqa serve
```

`console` prints finished spans to stderr. `otlp` sends them over OTLP/HTTP and reads the
standard `OTEL_EXPORTER_OTLP_*` variables for the endpoint, headers and timeout, so it works
with the OpenTelemetry Collector, Jaeger or any backend that takes OTLP. `OTEL_SERVICE_NAME`
overrides the service name, which defaults to `docqa`.

Each question produces one trace:

```text
docqa.ask        retriever, generator, k, abstained, abstain_reason, grounded,
 |               coverage, relevance, citations, dropped_citations, latency_ms
 +- docqa.retrieve   retriever, k, hits
 |   +- docqa.rerank     reranker, candidates (only with DOCQA_RERANKER set)
 +- docqa.generate   generator, passages, abstained (skipped when the service refuses early)
```

All attributes carry a `docqa.` prefix. `abstain_reason` says which check refused: `coverage`,
`relevance` (the reranker score), `no_hits` or `generator`. A provider failure marks
`docqa.generate` and `docqa.ask` as errors with the exception attached. `POST /search` emits
`docqa.retrieve` on its own.

`docqa serve` writes logs to stderr as one JSON object per line: `service ready` at startup,
`ask finished` per question with the span's fields plus `question_chars`, and `ask failed`
when the Claude or Ollama call fails (the API then returns 502). With tracing on, `ask finished` and
`ask failed` also carry the `trace_id` and `span_id` of their trace, so a slow, refused or
failed question in the logs leads straight to its spans. With tracing off there are no ids.
Neither logs nor spans contain the question text, only its length (`question_chars`), since
questions can hold things users would not want stored. Uvicorn's own access log keeps its
usual format.

| Variable | Default | Meaning |
|---|---|---|
| `DOCQA_TRACING` | `off` | `off`, `console` or `otlp` (the last two need `uv sync --extra otel`) |
| `DOCQA_LOG_FORMAT` | `json` | `json` or `text` |
| `DOCQA_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` (any case) |

The code is in `src/docqa/observability.py`.

## Design notes

The decisions above in more detail, with what the evaluation showed for each.

### 1. Every model sits behind a small interface, and the default needs no model at all

Retrieval (`Retriever`), embeddings (`Embedder`) and answer generation (`Generator`) are
`typing.Protocol` classes with one or two methods each. The concrete pieces are:

* **BM25** for exact terms. Technical questions reuse identifiers such as `__exit__` or
  `default_factory`, and a lexical index matches those precisely.
* **LSA** (TF-IDF followed by a truncated SVD, about forty lines of numpy) for dense
  retrieval. It catches paraphrases BM25 misses, and it trains on the corpus at startup
  in under a second, with nothing to download.
* **Hybrid** retrieval fuses the two ranked lists with reciprocal rank fusion. RRF only
  looks at ranks, so it does not need BM25's unbounded scores and cosine similarities
  calibrated onto one scale.
* **Extractive** answers quote the best matching sentences. They cannot invent a fact and
  their citations are correct by construction, which makes them the baseline any LLM has
  to beat.
* **Claude** through the official `anthropic` SDK, with the server-side refusal fallback
  turned on and refusals mapped to an abstention.
* **Ollama** over its `/api/chat` route for a local model, so an LLM answer is possible
  fully offline.

Swapping LSA for a neural embedding model means writing one class with `fit` and `embed`;
the service does not change.

### 2. The evaluation set includes questions the service must refuse

`data/eval/golden.jsonl` holds 37 hand-written cases: 30 answerable questions labelled with
the PEPs that answer them and a few keywords a correct answer should contain, plus 7
questions the corpus cannot answer (Kubernetes, the Eiffel Tower, how Python's garbage
collector finds cycles). Besides the gated metrics, `docqa eval` reports recall@1, the
grounded rate, how often the service refused answerable and unanswerable questions, and p50
and p95 latency per question.

Current results on the bundled corpus, extractive generator, `k = 4`:

| retriever | R@1 | R@k | MRR | keyword recall | citation precision | abstention accuracy |
|---|---|---|---|---|---|---|
| bm25 | 0.967 | 0.967 | 0.967 | 0.733 | 0.955 | 1.000 |
| dense (LSA) | 0.933 | 1.000 | 0.958 | 0.767 | 0.976 | 0.973 |
| hybrid | 0.967 | 0.967 | 0.967 | 0.733 | 0.976 | 1.000 |

The honest reading: on this set the three retrievers are within one question of each other.
Hybrid stays the default because its two inputs fail on different kinds of questions, and
here it matched BM25 on ranking and LSA on citation precision. But 37 cases cannot separate
the three with confidence.

The harness also changed decisions:

* I tried Snowball stemming in the tokenizer. It moved some metrics up and others down
  with no net gain, so the dependency did not go in.
* Requiring each further quoted sentence to score at least 70% of the best one, and skipping
  sentences that look like code, raised citation precision and cost a little keyword recall.
  That is the trade I wanted for a system whose selling point is trustworthy citations.
* The sentence splitter was breaking inline numbered lists ("in the following order: 1.
  Standard library imports. 2. ...") into fragments, which showed up as a failed keyword
  check on the import-order question. It now keeps them together.

Every one of those changes, and the floors in `thresholds.json`, came from reading failures
on these same 37 questions, so the golden numbers flatter the system. To measure by how much,
`data/eval/heldout.jsonl` asks 37 new questions in the same style about the same twelve PEPs:
30 answerable (every PEP is covered, each keyword checked against the PEP text before any run)
and 7 the corpus cannot answer, two of them near-misses the PEPs touch on (installing with
pip, rounding a `Decimal`). The file was committed before the service had seen a single
question from it. Reading the first run's failures turned up one label error, fixed in its
own commit: PEP 484 also describes `get_type_hints`, so it is now a relevant document for that
question. No question or keyword changed. Two caveats: three questions draw on the same
passage as a golden question (docstring quotes, comment line length, `:=` in a lambda), and a
few keywords (`Any`, `None`, `Error`) are loose enough to match by accident, as some golden
keywords are. I left both as written rather than edit the set after seeing results.

Hybrid retriever, extractive generator, `k = 4`:

| set | R@1 | R@k | MRR | keyword recall | citation precision | abstention accuracy |
|---|---|---|---|---|---|---|
| golden (tuned on) | 0.967 | 0.967 | 0.967 | 0.733 | 0.976 | 1.000 |
| held-out | 0.933 | 1.000 | 0.967 | 0.733 | 0.932 | 0.892 |

Ranking holds up: the right PEP is in the top 4 for every answerable held-out question.
Answering does not. Abstention accuracy falls to 0.892, below the 0.95 floor the golden set
passes. The coverage check refused 2 of the 30 answerable questions (the `isinstance` and
`re.Pattern` questions score 0.46 and 0.47, just under the 0.5 cut) and answered 2 of the 7
unanswerable ones, both near-misses: the pip question gets PEP 484's sentence about stubs
installable by pip, and the `Decimal` one gets PEP 343's `Decimal` context manager. Citation
precision drops from 0.976 to 0.932. With the cross-encoder and its score check (CI's rerank
job), held-out abstention accuracy is 0.946, still just under the floor: it refuses 1
answerable question and answers 1 unanswerable one, with R@1 0.933 and citation precision
0.909. So the gate's abstention floor describes the questions it was tuned on, not new ones,
and near-misses are the weak spot here too (section 4).

The held-out set is reported in CI, never gated, and nothing should be tuned against it. Once
a change is made to fix one of its failures, it is no longer held out and needs replacing with
new questions.

**Is the answer threshold part of the flattery?** `docqa crossval` tests that one number. It
splits the 37 golden questions into 5 folds with the unanswerable ones spread across them,
fits the coverage threshold on 4 folds with the same rule `docqa calibrate` uses, answers the
fifth fold through the real service with that threshold, and pools the five held-out folds
into one report. No question is scored by a threshold fitted on it. Hybrid retriever,
extractive generator, `k = 4`, seed 0:

| threshold | value | scored on | keyword recall | citation precision | abstention accuracy | refused answerable | refused unanswerable |
|---|---|---|---|---|---|---|---|
| configured | 0.500 | all 37 | 0.733 | 0.976 | 1.000 | 0 of 30 | 7 of 7 |
| fitted on all 37 | 0.522 | the same 37 | 0.733 | 0.976 | 1.000 | 0 of 30 | 7 of 7 |
| 5-fold | 0.503 to 0.522 | held-out folds | 0.733 | 0.976 | 1.000 | 0 of 30 | 7 of 7 |

The held-out folds score the same as the in-sample fit. On the golden set every answerable
question has coverage of at least 0.570 and every unanswerable one at most 0.475, so any cut in
that gap separates them, and each fold's cut lands in it. Seeds 1 to 3, 10 folds and
leave-one-out (37 folds) gave the same held-out scores, and BM25's held-out scores also matched
its in-sample ones. Dense (LSA) is the one retriever where the in-sample fit flatters: fitted
on all 37 its threshold is 0.380 and abstention accuracy 0.973, while the 5-fold held-out
folds get 0.946.

So the drop on the held-out set (1.000 to 0.892 above) does not come from fitting 0.5 to the
golden questions. It comes from the questions themselves: the held-out set has answerable
questions below 0.5 and near-misses above it, which the golden set does not. Cross-validation
cannot fix that, and the other choices made while reading golden failures (the sentence
filters, the floors in `thresholds.json`) are not refitted per fold. The remedy is more
labelled questions. The reranker's threshold is already fitted on its own calibration set
(section 4), so `crossval` covers only the coverage check and refuses to run with
`DOCQA_RERANKER` set.

### 3. Decide whether to answer before generating, then verify the citations after

Before any generator runs, the service computes **coverage**: the IDF-weighted share of the
question's terms that appear in the best retrieved passage. Rare terms dominate, so "how
does the garbage collector detect reference cycles" scores 0.41 against passages that only
share common words, while real questions score 0.57 and above. Below the threshold (0.5)
the service says "I don't know" without calling the generator at all. That is cheaper when
the generator is a paid API, and it removes the most common way a retrieval system
embarrasses itself: a fluent answer built on passages that never mention the subject.
The check counts words, so it also refuses questions phrased in other words than the
documents use; section 4 measures that and replaces it when reranking is on.

After generation, every `[n]` marker is mapped back to the passage it names. Markers that
point at a passage the generator was never given are removed from the citation list,
reported in `dropped_citations`, and the answer is marked `grounded: false`. An answer
with no citations is also not grounded, and neither is one where any sentence carries no
marker: one cited sentence does not vouch for an uncited one beside it. An answer the
model cut off at its output token limit is returned with `truncated: true` and is not
grounded either, however well its surviving sentences are cited. Clients get a machine-readable signal for "the
model went off script" instead of having to trust the text.

### 4. Reranking fixes hard questions, and its score is a better reason to answer

A cross-encoder reads the question and a passage together and scores the pair, so it can
tell that "the plus and minus signs" is about binary operators even when the passage never
uses those words. It is too slow to score every chunk, so it only reorders the first
stage's top 10 candidates. `RerankingRetriever` wraps any retriever, and
`CrossEncoderReranker` runs `ms-marco-MiniLM-L-6-v2` (about 80 MB) on CPU through
fastembed's ONNX runtime. It is an optional extra and off by default.

The golden set could not judge this: hybrid already ranks the right PEP first for 29 of 30
answerable questions. So I wrote `data/eval/hard.jsonl` before measuring anything: 24
answerable questions that avoid the documents' own wording or sit between two PEPs
(`ClassVar` lives in both PEP 526 and PEP 557), and 4 unanswerable ones about typing and
standard library features the corpus does not cover (`TypedDict`, `ParamSpec`, `tomllib`).
A review later added 6 near-misses that reuse the corpus's own words for another language
("the maximum line length for JavaScript", "Rust docstrings"), which an off-topic question
never tests.

**The first result was half a win.** Reranking moved the right PEP to the top for three
more hard questions, but the word-coverage check from section 3 still refused 13 of the 24,
because a reworded question shares few words with its answer. Better ranking cannot help a
check that counts shared words.

**So with reranking on, the reranker's score decides.** The service answers when the best
passage scores at least `DOCQA_RERANK_THRESHOLD` (default -0.7) and keeps the coverage check
when reranking is off. The threshold comes from a third question set,
`data/eval/calibration.jsonl` (20 answerable, 12 near-miss unanswerable), that the
reported numbers never touch. `docqa calibrate` scores it and picks the single cut that
best separates the two groups, preferring the widest gap on ties. On those 32 questions
the cut is right 72% of the time, against 66% for the coverage check. I kept it to one
number, because fitting a second one (coverage) to 32 questions would mostly fit noise. CI
reruns the calibration on every push with `--check`, which fails the build if the configured
threshold gets fewer of those questions right than a fresh fit, so a new model or data
change can't leave a stale cut in place.

Results from CI (GitHub-hosted Ubuntu runner, hybrid first stage, extractive generator,
`k = 4`). Latency is per question through `QAService.ask`; the ranges cover several CI
runs, because shared runners vary a lot:

| set | pipeline | R@1 | MRR | keyword recall | citation precision | abstention accuracy | p50 latency |
|---|---|---|---|---|---|---|---|
| golden (37) | hybrid, coverage check | 0.967 | 0.967 | 0.733 | 0.976 | 1.000 | 1 to 2 ms |
| golden (37) | + rerank, coverage check | 0.967 | 0.967 | 0.767 | 0.977 | 1.000 | 0.3 to 0.5 s |
| golden (37) | + rerank, score check (default) | 0.967 | 0.967 | 0.767 | 0.977 | 1.000 | 0.3 to 0.5 s |
| hard (34) | hybrid, coverage check | 0.792 | 0.875 | 0.292 | 0.875 | 0.471 | about 1 ms |
| hard (28) | + rerank, coverage check | 0.917 | 0.938 | 0.250 | 0.933 | 0.500 | 0.3 to 0.5 s |
| hard (34) | + rerank, score check (default) | 0.917 | 0.938 | 0.333 | 0.867 | 0.676 | 0.3 to 0.5 s |

The middle hard row predates the 6 near-misses and has not been rerun on them; CI only runs
the two configurations that ship. On the 24 answerable hard questions nothing changed.

What the numbers say:

* **Ranking:** on the hard set three more of the 24 answerable questions get the right PEP
  first (R@1 0.792 to 0.917). BM25 and LSA both reach 0.917 once reranked, so the reranker,
  not the first stage, sets the ceiling. The golden set has no headroom and does not move.
* **Answering:** the score check cuts refusals of answerable hard questions from 13 of 24
  to 6. It refuses all 7 unanswerable golden questions and the 4 original unanswerable
  hard ones, but only 1 of the 6 near-misses.
  Keyword recall on the hard set rises from 0.292 to 0.333.
* **The cost of answering more:** citation precision on the hard set drops from 0.933 (the
  reranked pipeline with the coverage check) to 0.867: some of the newly answered questions
  also cite passages from PEPs that do not answer them.
* **Near-miss questions are the weak spot.** The coverage check answers "What is the
  maximum line length for JavaScript code?" with PEP 8's 79 characters, and both pipelines
  answer 5 of the 6 cross-language near-misses in the hard set. The calibration set
  shows the same thing: 4 of its 12 near-misses score
  above the threshold, among them "the Self type" (7.8) and "the @override decorator"
  (3.7). Both are typing features this corpus never covers, but the cross-encoder sees
  passages about annotating methods and rates them relevant. Telling "on topic" from
  "answers the question" needs more than one score; an LLM generator that may abstain is
  the next thing to measure here.
* **Latency:** ten candidates cost 0.3 to 0.5 seconds per question on a CI runner, hundreds
  of times the first stage. Twenty candidates cost roughly 0.7 to 1.1 seconds and gave the
  same hard-set ranking, so the pool is 10. I chose that by looking at both sets, so the hard
  set is no longer a clean held-out test for that one setting.

Keyword-heavy technical questions are already ranked correctly without reranking. Turn it on
(`DOCQA_RERANKER=cross-encoder`) when users phrase questions in their own words.

## Engineering notes

* **Typing:** `mypy --strict` passes on the package. Pydantic v2 models are the single
  definition of every request, response and evaluation record.
* **Async where it matters:** the API is async end to end. Retrieval is CPU-bound numpy and
  dict work, so it runs in a worker thread (`anyio.to_thread`) instead of blocking the event
  loop; LLM calls use async clients.
* **Chunking:** chunks never cross a section heading, so a citation points at one topic.
  Each chunk is indexed with its document title and section heading prepended, which helps
  short passages that never repeat their subject. Overlap between chunks is whole sentences,
  so a quoted sentence never starts mid-thought.
* **Tooling:** uv with a lockfile, ruff for linting and formatting, pytest with
  pytest-asyncio, and a two-stage Docker image that runs as a non-root user with a health
  check.

## Limitations and what I would do next

* **The golden numbers are optimistic.** The fixes above came from reading failures on the
  same 37 questions the gate scores. Cross-validating the coverage threshold (section 2)
  shows the threshold is not where the optimism comes from: held-out folds score the same as
  the in-sample fit. The held-out set still measures a gap: abstention accuracy drops from
  1.000 to 0.892 on new questions, below the floor. The hard and held-out sets are reported,
  not gated, but with 24 and 30 answerable questions one case moves R@1 by three to four
  points.
* **Keyword recall gives credit it should not.** Graded against their references, the
  extractive answers to the golden set score 0.633 against keyword recall's 0.733: two
  answers contain the keyword and are wrong, and two are only partly right ("Checking the
  judge against graded answers"). Those grades have not been read by a person yet. The LLM
  judge is built to replace the keyword check. It agreed with those grades on 29 of 30
  answers in its first run, but it has only been checked on the extractive generator's
  answers, and the grades are not yet a person's. Each
  `docqa eval` judge run costs one API call per referenced case for each retriever and
  rerank pass, 3 with the default `--retriever all`.
* **Neither answer check separates cleanly.** The coverage check refuses reworded
  questions, and the reranker score answers some near-miss questions (section 4). The
  calibration set has 32 questions, so the -0.7 threshold is a rough fit; a few hundred
  labelled questions would pin it down.
* **The extractive generator cannot synthesize.** It quotes; it does not combine two
  passages into one sentence. That is the job of the LLM providers. Claude has one scored run
  on the golden set (see "Scoring Claude" above). Ollama has not been scored, because that
  needs a local GPU.
* **The index is held in memory while the service runs.** `docqa index` saves it to disk so
  startup can skip rebuilding it (see "Saving the index"), but every query still searches
  in-memory structures, and LSA compares the question against every chunk. That is fine for
  thousands of chunks. Beyond that, the `Retriever` protocol is where a vector database would
  plug in.

## Project layout

```text
src/docqa/
  api.py            FastAPI app factory and routes
  service.py        retrieve, decide, generate, verify
  corpus.py         loading and heading-aware chunking
  retrieval/        BM25, LSA dense, hybrid (RRF), cross-encoder reranking, term statistics,
                    saving and loading the index (persist.py)
  answer/           extractive, Anthropic and Ollama generators, prompt
  eval/             dataset schema, metrics, runner, threshold calibration, cross-validation,
                    LLM judge
  cli.py            docqa serve | ask | eval | calibrate | crossval | index
data/corpus/        sample documents (public domain PEPs)
data/eval/          golden, hard, calibration and held-out sets, CI thresholds
tests/              unit, API and evaluation tests with fake providers
docs/               architecture diagram and decision records
```

## License

MIT for the code. The sample documents in `data/corpus` are Python Enhancement Proposals,
each placed in the public domain by its authors (some are also offered under CC0-1.0); see
`data/corpus/NOTICE.md`.
