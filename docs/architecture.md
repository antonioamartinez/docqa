# Architecture

docqa is one framework-free core, `QAService`, with three thin callers around it: the FastAPI
app, the command line, and the evaluation harness. Everything that varies (retrieval method,
reranker, answer generator) is chosen from `Settings` at startup and plugged in behind a small
`typing.Protocol`, so the service code never changes when a provider does. The index is built
in memory from a folder of documents when the service starts, or loaded from files that
`docqa index` saved when `DOCQA_INDEX_DIR` is set and the corpus has not changed.

```mermaid
flowchart LR
    subgraph callers["Callers"]
        api["api.create_app<br/>FastAPI routes"]
        cli["cli.main<br/>serve, ask, eval, judge-check, calibrate, crossval, index"]
        runner["eval.runner.run_eval<br/>eval.calibrate, eval.crossval, eval.judge, eval.agreement"]
    end

    settings["config.Settings<br/>DOCQA_* env vars"]
    corpus[("data/corpus<br/>.md .rst .txt")]
    evalsets[("data/eval<br/>golden, hard, calibration, heldout<br/>thresholds.json")]

    subgraph core["QAService (service.py)"]
        search["search()"]
        decide["answer check<br/>coverage or reranker score"]
        generate["Generator.generate()"]
        verify["_resolve_citations()"]
    end

    loader["corpus.load_corpus<br/>corpus.chunk_corpus"]
    stats["retrieval.stats.TermStats<br/>IDF and coverage"]

    subgraph retrieval["Retriever protocol"]
        rerank["RerankingRetriever<br/>(optional)"]
        hybrid["HybridRetriever<br/>reciprocal rank fusion"]
        bm25["BM25Retriever"]
        dense["DenseRetriever<br/>+ LsaEmbedder"]
        ce["CrossEncoderReranker<br/>fastembed ONNX"]
    end

    subgraph generators["Generator protocol"]
        extractive["ExtractiveGenerator<br/>(default)"]
        anthropic["AnthropicGenerator"]
        ollama["OllamaGenerator"]
    end

    api --> core
    cli --> core
    runner --> core
    runner -. reads .-> evalsets
    settings --> core
    corpus --> loader --> stats
    loader --> retrieval
    search --> rerank
    rerank --> hybrid
    rerank --> ce
    hybrid --> bm25
    hybrid --> dense
    search --> decide
    stats --> decide
    decide -- supported --> generate
    generate --> extractive
    generate --> anthropic
    generate --> ollama
    generate --> verify
    verify --> answer["models.Answer<br/>text, citations, abstained, grounded"]
    decide -- not supported --> answer
```

A request flows left to right. `QAService.search` asks the configured retriever for the top
`k` chunks (with reranking on, the first stage supplies 10 candidates and the cross-encoder
reorders them). The answer check runs before any generator: with a reranker and a threshold
it compares the top reranker score, otherwise it compares the word coverage that `TermStats`
computes. If the check passes, the generator writes text with `[n]` markers, and
`_resolve_citations` maps each marker back to a passage it was actually given. The result is a
Pydantic `Answer` that the API returns, the CLI prints and the harness scores.

## Decisions

These records describe choices already in the code.

### ADR 1: One service object for serving, the CLI and evaluation

Context: an evaluation is only worth gating on if it measures the code that serves traffic.
Separate scoring scripts tend to drift from the request path.

Decision: `QAService` holds the whole pipeline and has no web framework dependency. The
FastAPI layer in `api.py` only validates input and maps `GeneratorError` to HTTP 502. The CLI
and `eval.runner` build the same object through `QAService.from_settings`.

Consequences: a change to chunking, ranking or the answer check shows up in the evaluation on
the same commit. The harness calls the service sequentially, so latency numbers stay
comparable between runs, at the cost of slower evaluations against a remote provider.

### ADR 2: Small protocols, and a default that needs no model, key or network

Context: CI has to be fast and hermetic, and the project should still run with Claude, a local
model or a neural reranker when someone wants them.

Decision: `Retriever`, `Embedder`, `Generator` and `Reranker` are `typing.Protocol` classes
with one or two methods. The default stack is BM25 plus an LSA embedder (TF-IDF and a
truncated SVD in numpy) fused with reciprocal rank fusion, and an extractive generator that
quotes sentences. Claude, Ollama and the cross-encoder are optional extras selected by
environment variables.

Consequences: every test runs offline with fakes (a fake SDK client, `httpx.MockTransport`, a
fake reranker), and the default evaluation is reproducible on any machine. The default cannot
synthesize an answer from two passages, and LSA is a deliberately simple embedder. Each is
one class away from being replaced.

### ADR 3: Decide whether to answer before generating, and verify citations after

Context: the most damaging failure of a retrieval system is a fluent answer built on passages
that do not mention the subject. A paid generator also costs money on every call.

Decision: `QAService.ask` refuses with "I don't know" before calling the generator when the
best passage does not support the question. Without a reranker the test is IDF-weighted word
coverage against `DOCQA_ABSTAIN_THRESHOLD`; with one, the top reranker score against
`DOCQA_RERANK_THRESHOLD`. After generation, markers that point at passages the generator never
saw are dropped and reported, and the answer is marked `grounded: false`. So is an answer
with any sentence that carries no marker.

Consequences: unsupported questions cost no generator call, and clients get a machine-readable
flag instead of trusting the text. The coverage check refuses questions worded differently
from the documents, which is why the reranker's score takes over when reranking is on. Neither
check separates on-topic from answerable perfectly.

### ADR 4: The evaluation set gates CI, and its answer threshold is fitted elsewhere

Context: answer quality regresses quietly. Unit tests do not notice when a ranking tweak makes
answers worse.

Decision: `docqa eval --gate` runs `data/eval/golden.jsonl`, which includes questions the
service must refuse, and exits non-zero when any metric falls below its floor in
`data/eval/thresholds.json`. The reranker's answer threshold comes from
`data/eval/calibration.jsonl` through `docqa calibrate`, a set the reported numbers never use.
The harder paraphrase set is reported in CI but not gated. `data/eval/heldout.jsonl` asks
new questions in the golden set's style and is also reported, not gated, and should not be
tuned against.

Consequences: a quality regression fails a pull request the same way a broken test does. The
floors were set while reading failures on the same golden set they gate, so they are
optimistic; the held-out set measures by how much. `docqa crossval` fits the coverage
threshold with k-fold cross-validation on the golden set and reports the held-out folds,
which separates the optimism of that one fitted number from the optimism of the questions. The sets are small enough that one
question moves a metric by several points.
