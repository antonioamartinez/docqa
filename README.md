# docqa

A small question answering service that answers only from its documents, cites every
sentence, says "I don't know" when the documents do not cover the question, and is
measured on every commit by an evaluation set that can fail the build.

It ships with twelve Python Enhancement Proposals (PEP 8, PEP 484, PEP 634 and others) as
sample data, so you can ask it things like "how do I give a dataclass field a mutable
default?" and get an answer with a pointer to the passage it came from. Point it at any
folder of Markdown, reStructuredText or plain text files and it works the same way.

The default configuration needs no API key, no model download and no network. Claude (via
the official Anthropic SDK) and local models served by Ollama plug in through the same
interface, and an optional cross-encoder reranker can reorder what retrieval finds.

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

## Running it

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras          # create .venv from the lockfile
uv run docqa serve            # API on http://127.0.0.1:8000, docs at /docs
uv run docqa eval             # score all three retrievers on the golden set
uv run docqa eval --rerank both   # the same, with and without the reranker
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
| `DOCQA_ABSTAIN_THRESHOLD` | `0.5` | Minimum question coverage before the service will answer |
| `DOCQA_ANTHROPIC_MODEL` | `claude-opus-5-5` | Used when the generator is `anthropic` (reads `ANTHROPIC_API_KEY`) |
| `DOCQA_OLLAMA_URL` / `DOCQA_OLLAMA_MODEL` | `http://localhost:11434` / `llama3.2` | Used when the generator is `ollama` |

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness plus corpus size and the active retriever and generator |
| `GET` | `/documents` | Indexed documents with their chunk counts |
| `POST` | `/search` | `{"query": "...", "k": 5}` returns ranked passages with scores |
| `POST` | `/ask` | `{"question": "...", "k": 4}` returns an answer, citations and flags |

FastAPI publishes the OpenAPI schema at `/openapi.json` and interactive docs at `/docs`.
Invalid input returns 422. If an LLM provider fails, the API returns 502 with the reason,
not a 500 with a stack trace.

## How a question is answered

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
coverage check: do the passages contain the question's rare terms? -- no --> "I don't know"
   | yes
   v
generator writes an answer with [n] citations (extractive, Claude or Ollama)
   |
   v
verify citations against the passages it was given --> answer, citations, grounded flag
```

`QAService` in `src/docqa/service.py` owns that pipeline. The HTTP layer, the CLI and the
evaluation harness all call the same service object, so the numbers the evaluation reports
describe the code the API runs.

## Design choices

These are the decisions worth defending, and the reasoning behind each.

### 1. Every model sits behind a small interface, and the default needs no model at all

Retrieval (`Retriever`), embeddings (`Embedder`) and answer generation (`Generator`) are
`typing.Protocol` classes with one or two methods each. The concrete pieces are:

* **BM25** for exact terms. Technical questions reuse identifiers such as `__exit__` or
  `default_factory`, and a lexical index matches those precisely.
* **LSA** (TF-IDF followed by a truncated SVD, about forty lines of numpy) for dense
  retrieval. It catches paraphrases BM25 misses, and it trains on the corpus at startup
  in well under a second, with nothing to download.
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

The payoff is in testing. The Anthropic and Ollama adapters are covered by tests that use a
fake SDK client and `httpx.MockTransport`, so CI checks request shape, refusal handling and
error mapping without a key or a network call. Swapping LSA for a neural embedding model
means writing one class with `fit` and `embed`; the service does not change.

### 2. An evaluation set gates the build, and it includes questions the service must refuse

`data/eval/golden.jsonl` holds 37 hand-written cases: 30 answerable questions labelled with
the PEPs that answer them and a few keywords a correct answer should contain, plus 7
questions the corpus cannot answer (Kubernetes, the Eiffel Tower, how Python's garbage
collector finds cycles). `docqa eval` runs every case through the real service and reports:

* retrieval: recall@1, recall@k and mean reciprocal rank at the document level
* answers: keyword recall, citation precision (share of citations that point at a relevant
  document) and grounded rate
* refusals: how often it abstained on answerable questions and how often it correctly
  abstained on unanswerable ones
* latency: p50 and p95 per question

`data/eval/thresholds.json` sets minimums, and CI runs `docqa eval --gate`, which exits
non-zero when a metric drops below its floor. A change to chunking, ranking or the prompt
that quietly makes answers worse fails the pull request the same way a broken unit test
does. The full per-question report is uploaded as a CI artifact.

Current results on the bundled corpus, extractive generator, `k = 4`:

| retriever | R@1 | R@k | MRR | keyword recall | citation precision | abstention accuracy |
|---|---|---|---|---|---|---|
| bm25 | 0.967 | 0.967 | 0.967 | 0.733 | 0.955 | 1.000 |
| dense (LSA) | 0.933 | 1.000 | 0.958 | 0.767 | 0.976 | 0.973 |
| hybrid | 0.967 | 0.967 | 0.967 | 0.733 | 0.976 | 1.000 |

The honest reading: on this set the three retrievers are within one question of each other.
Hybrid stays the default because it never did worse than the better of its two inputs here,
and the two inputs fail on different kinds of questions, but 37 cases cannot separate them
with confidence. Median latency was 1 to 2 ms per question in the development container.

The harness also changed decisions:

* I tried Snowball stemming in the tokenizer. It moved some metrics up and others down
  with no net gain, so the dependency did not go in.
* Requiring the second quoted sentence to score at least 70% of the best one, and skipping
  sentences that look like code, raised hybrid citation precision from 0.889 to 0.976 and
  cost a little keyword recall (0.767 to 0.733). That is the trade I wanted for a system
  whose selling point is trustworthy citations.
* The sentence splitter was breaking inline numbered lists ("in the following order: 1.
  Standard library imports. 2. ...") into fragments, which showed up as a failed keyword
  check on the import-order question. It now keeps them together.

### 3. Decide whether to answer before generating, then verify the citations after

Before any generator runs, the service computes **coverage**: the IDF-weighted share of the
question's terms that appear in the best retrieved passage. Rare terms dominate, so "how
does the garbage collector detect reference cycles" scores 0.41 against passages that only
share common words, while real questions score 0.57 and above. Below the threshold (0.5)
the service says "I don't know" without calling the generator at all. That is cheaper when
the generator is a paid API, and it removes the most common way a retrieval system
embarrasses itself: a fluent answer built on passages that never mention the subject.

After generation, every `[n]` marker is mapped back to the passage it names. Markers that
point at a passage the generator was never given are removed from the citation list,
reported in `dropped_citations`, and the answer is marked `grounded: false`. An answer
with no citations is also not grounded. Clients get a machine-readable signal for "the
model went off script" instead of having to trust the text.

### 4. Reranking earns its place on hard questions, and costs half a second

A cross-encoder reads the question and a passage together and scores the pair, so it can
tell that "the plus and minus signs" is about binary operators even when the passage never
uses those words. It is too slow to score every chunk, so it only reorders the first
stage's top candidates. `RerankingRetriever` wraps any retriever, and
`CrossEncoderReranker` runs `ms-marco-MiniLM-L-6-v2` (about 80 MB) on CPU through
fastembed's ONNX runtime. It is an optional extra and off by default. Tests use a fake
reranker and a fake fastembed encoder; a separate CI job runs the real model against both
evaluation sets and gates the reranked pipeline on the golden-set thresholds.

The golden set could not judge this: hybrid already ranks the right PEP first for 29 of 30
answerable questions. So I wrote `data/eval/hard.jsonl` before measuring anything: 24
answerable questions that avoid the documents' own wording or sit between two PEPs
(`ClassVar` lives in both PEP 526 and PEP 557), and 4 unanswerable ones about typing and
standard library features the corpus does not cover (`TypedDict`, `ParamSpec`, `tomllib`).

Results from CI (GitHub-hosted Ubuntu runner, hybrid first stage, extractive generator,
`k = 4`). Latency is per question through `QAService.ask`; the ranges cover three CI runs,
because shared runners vary a lot:

| set | pipeline | R@1 | MRR | citation precision | abstention accuracy | p50 latency |
|---|---|---|---|---|---|---|
| golden (37) | hybrid | 0.967 | 0.967 | 0.976 | 1.000 | 1 to 2 ms |
| golden (37) | + rerank top 10 | 0.967 | 0.967 | 0.977 | 1.000 | 0.4 s |
| golden (37) | + rerank top 20 | 0.967 | 0.983 | 0.955 | 1.000 | 0.7 to 1.1 s |
| hard (28) | hybrid | 0.792 | 0.875 | 0.875 | 0.536 | about 1 ms |
| hard (28) | + rerank top 10 | 0.917 | 0.938 | 0.933 | 0.500 | 0.3 to 0.5 s |
| hard (28) | + rerank top 20 | 0.917 | 0.938 | 0.875 | 0.500 | 0.7 to 1.1 s |

What the numbers say:

* **It fixes ranking on paraphrased questions.** On the hard set, three more of the 24
  answerable questions get the right PEP first (R@1 0.792 to 0.917). BM25 and LSA both
  reach 0.917 once reranked, so the reranker, not the first stage, sets the ceiling.
* **It does nothing measurable on the golden set.** There is no headroom left there, and
  with 20 candidates one citation got worse.
* **It is hundreds of times slower.** Ten candidates cost 0.3 to 0.5 seconds per question on
  a CI runner; twenty cost up to a second and bought nothing on the hard set. That is why the
  default pool is 10. I chose that by looking at both sets, so the hard set is no longer a
  clean held-out test for that one setting.
* **It does not fix the real problem the hard set exposed.** The coverage check that
  decides whether to answer is lexical: without reranking it refuses 13 of the 24
  paraphrased answerable questions, and with reranking one more answer-or-refuse decision
  goes wrong. Better ranking cannot help a check that counts shared words. The next step is
  to use the cross-encoder's own score as the answerability signal, calibrated on questions
  it was not tuned on.

Reranking stays off by default for those reasons: for keyword-heavy technical questions
the first stage is already right, and the gain on paraphrases is not yet worth half a
second until abstention stops throwing those questions away.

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
  pytest-asyncio, coverage at about 96%, CI on Python 3.12 and 3.13, and a two-stage Docker
  image that runs as a non-root user with a health check.

## Limitations and what I would do next

* **The thresholds were tuned on the same 37 questions they gate.** The fixes above came
  from reading failures on this set, so the numbers are optimistic. The hard set was
  written separately and is reported, not gated, but at 28 questions one case moves R@1 by
  four points.
* **Keyword recall undercounts correct answers.** "Assigning to fields will generate an
  exception" is right for the frozen dataclass question but misses the expected keyword
  `FrozenInstanceError`. An LLM judge with a small human-labelled calibration set would
  measure correctness better, at a cost per run.
* **The abstention margin is narrow.** The highest scoring unanswerable question sits at
  0.47 coverage and the lowest answerable one at 0.57. A larger set of hard negatives would
  show whether 0.5 holds up.
* **The extractive generator cannot synthesize.** It quotes; it does not combine two
  passages into one sentence. That is the job of the LLM providers, which I have not yet
  scored against the golden set because doing so costs API calls (Claude) or a local GPU
  (Ollama). `DOCQA_GENERATOR=anthropic uv run docqa eval --retriever hybrid` produces that
  comparison.
* **The index lives in memory** and is rebuilt at startup. That is fine for thousands of
  chunks. Beyond that, the `Retriever` protocol is where a vector database or a persisted
  BM25 index would plug in.

## Project layout

```text
src/docqa/
  api.py            FastAPI app factory and routes
  service.py        retrieve, decide, generate, verify
  corpus.py         loading and heading-aware chunking
  retrieval/        BM25, LSA dense, hybrid (RRF), cross-encoder reranking, term statistics
  answer/           extractive, Anthropic and Ollama generators, prompt
  eval/             dataset schema, metrics, runner
  cli.py            docqa serve | ask | eval
data/corpus/        sample documents (public domain PEPs)
data/eval/          golden set, hard set and CI thresholds
tests/              unit, API and evaluation tests with fake providers
```

## License

MIT for the code. The sample documents in `data/corpus` are Python Enhancement Proposals,
each placed in the public domain by its authors (some are also offered under CC0-1.0); see
`data/corpus/NOTICE.md`.
