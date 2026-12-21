"""Command line entry point: `docqa serve`, `docqa ask`, `docqa eval`, `docqa index`."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from docqa.config import RetrieverKind, Settings

RETRIEVERS: tuple[RetrieverKind, ...] = ("bm25", "dense", "hybrid")
DEFAULT_INDEX_DIR = Path(".cache/index")


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from docqa.api import create_app
    from docqa.observability import configure_logging, configure_tracing

    settings = Settings()
    configure_logging(settings)
    configure_tracing(settings)
    uvicorn.run(create_app(settings), host=args.host, port=args.port)
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from docqa.observability import configure_tracing
    from docqa.service import QAService

    # Tracing only: stdout carries the answer, and log lines on stderr would add nothing.
    settings = Settings()
    configure_tracing(settings)
    service = QAService.from_settings(settings)
    answer = asyncio.run(service.ask(args.question))
    print(answer.model_dump_json(indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from docqa.eval.dataset import load_cases, load_thresholds
    from docqa.eval.judge import JudgeError, build_judge
    from docqa.eval.runner import EvalReport, render_table, run_eval
    from docqa.retrieval.factory import build_reranker
    from docqa.service import QAService

    base = Settings()
    kinds: Sequence[RetrieverKind] = RETRIEVERS if args.retriever == "all" else (args.retriever,)
    cases = load_cases(args.cases)
    mode = args.rerank or ("on" if base.reranker != "none" else "off")
    passes = {"off": (False,), "on": (True,), "both": (False, True)}[mode]
    # One reranker for every pass, so the model loads once.
    reranker = build_reranker(base.model_copy(update={"reranker": "cross-encoder"}))
    judge_kind = args.judge or base.judge
    referenced = sum(c.reference is not None for c in cases if c.answerable)
    # The judge is a paid call per case, so it is not even built when no case can use it.
    try:
        judge = (
            build_judge(
                judge_kind,
                model=base.judge_model,
                max_tokens=base.judge_max_tokens,
                timeout_s=base.request_timeout_s,
            )
            if referenced
            else None
        )
    except JudgeError as exc:
        print(f"docqa eval: {exc}", file=sys.stderr)
        return 2

    reports: list[EvalReport] = []
    for kind in kinds:
        for rerank in passes:
            settings = base.model_copy(update={"retriever": kind, "reranker": "none"})
            service = QAService.from_settings(settings, reranker=reranker if rerank else None)
            reports.append(asyncio.run(run_eval(service, cases, judge=judge)))

    print(f"{len(cases)} cases from {args.cases}\n")
    print(render_table(reports))
    if judge_kind != "none" and judge is None:
        print(f"\njudge: no answerable case in {args.cases} has a reference answer; not called")
    for rep in reports:
        if rep.judge is not None:
            score = "n/a" if rep.judge.score is None else f"{rep.judge.score:.3f}"
            print(
                f"\njudge {rep.judge.judge} ({base.judge_model}) on {rep.retriever}: "
                f"mean score {score} over {rep.judge.judged} of {referenced} referenced cases, "
                f"{rep.judge.errors} failed"
            )
    if args.json:
        args.json.write_text(
            json.dumps([r.model_dump() for r in reports], indent=2), encoding="utf-8"
        )
        print(f"\nfull report written to {args.json}")

    if not args.gate:
        return 0
    wanted = base.retriever + ("+rerank" if base.reranker != "none" else "")
    gated = next((r for r in reports if r.retriever == wanted), reports[0])
    failures = gated.failures(load_thresholds(args.thresholds))
    if failures:
        print(f"\nGATE FAILED for retriever={gated.retriever}:", *failures, sep="\n  ")
        return 1
    print(f"\ngate passed for retriever={gated.retriever}")
    return 0


def _cmd_judge_check(args: argparse.Namespace) -> int:
    from docqa.eval.agreement import check_agreement, load_graded, render_agreement
    from docqa.eval.dataset import load_cases
    from docqa.eval.judge import JudgeError, build_judge

    base = Settings()
    judge_kind = args.judge or base.judge
    if judge_kind == "none":
        print("docqa judge-check: choose a judge with --judge or DOCQA_JUDGE", file=sys.stderr)
        return 2
    cases = load_cases(args.cases)
    try:
        graded = load_graded(args.graded, cases)
    except ValueError as exc:
        print(f"docqa judge-check: {args.graded}: {exc}", file=sys.stderr)
        return 2
    try:
        judge = build_judge(
            judge_kind,
            model=base.judge_model,
            max_tokens=base.judge_max_tokens,
            timeout_s=base.request_timeout_s,
        )
    except JudgeError as exc:
        print(f"docqa judge-check: {exc}", file=sys.stderr)
        return 2
    assert judge is not None
    report = asyncio.run(check_agreement(judge, graded, cases))
    print(f"{len(graded)} graded answers from {args.graded} ({base.judge_model})\n")
    print(render_agreement(report))
    if args.json:
        args.json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nfull report written to {args.json}")
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    from docqa.corpus import chunk_corpus, load_corpus
    from docqa.retrieval.factory import build_retriever
    from docqa.retrieval.persist import IndexStore

    settings = Settings()
    directory: Path = args.index_dir or settings.index_dir or DEFAULT_INDEX_DIR
    chunks = chunk_corpus(
        load_corpus(settings.corpus_dir),
        max_words=settings.chunk_words,
        overlap_words=settings.overlap_words,
    )
    if not chunks:
        print(f"no indexable text found in {settings.corpus_dir}", file=sys.stderr)
        return 1
    store = IndexStore(directory)
    build_retriever(
        args.retriever or settings.retriever, chunks, lsa_dim=settings.lsa_dim, store=store
    )
    print(f"{len(chunks)} chunks from {settings.corpus_dir}")
    for component, status in store.events:
        verb = "built and saved to" if status == "built" else "up to date, loaded from"
        print(f"{component}: {verb} {store.path(component)}")
    print(f"\nset DOCQA_INDEX_DIR={directory} to reuse it in serve, ask and eval")
    return 0


def _cmd_crossval(args: argparse.Namespace) -> int:
    from docqa.eval.crossval import cross_validate, render_crossval
    from docqa.eval.dataset import load_cases
    from docqa.service import QAService

    base = Settings()
    if base.reranker != "none":
        print(
            "crossval fits the word-coverage threshold, which only decides with reranking off; "
            "unset DOCQA_RERANKER",
            file=sys.stderr,
        )
        return 1
    settings = base.model_copy(update={"retriever": args.retriever or base.retriever})
    service = QAService.from_settings(settings)
    cases = load_cases(args.cases)
    report = asyncio.run(cross_validate(service, cases, folds=args.folds, seed=args.seed))

    print(
        f"{args.folds}-fold cross-validation of DOCQA_ABSTAIN_THRESHOLD on {args.cases}: "
        f"{len(cases)} cases, seed {args.seed}, retriever={settings.retriever}, "
        f"generator={service.generator.name}\n"
    )
    print(render_crossval(report))
    if args.json:
        args.json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nfull report written to {args.json}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from docqa.eval.calibrate import accuracy_at, choose_threshold, collect
    from docqa.eval.dataset import load_cases
    from docqa.retrieval.factory import build_reranker
    from docqa.service import QAService

    base = Settings()
    # Thresholds off while measuring, so every question is scored the same way.
    settings = base.model_copy(update={"reranker": "cross-encoder", "rerank_threshold": None})
    service = QAService.from_settings(settings, reranker=build_reranker(settings))
    cases = load_cases(args.cases)
    points = asyncio.run(collect(service, cases))

    print(f"{len(points)} of {len(cases)} cases from {args.cases}\n")
    print("| case | answerable | reranker score | coverage |\n|---|---|---|---|")
    for p in sorted(points, key=lambda p: p.relevance):
        print(f"| {p.id} | {p.answerable} | {p.relevance:.3f} | {p.coverage:.3f} |")

    labels = [p.answerable for p in points]
    scores = [p.relevance for p in points]
    best = choose_threshold(scores, labels)
    lexical = sum((p.coverage >= base.abstain_threshold) == p.answerable for p in points)
    print(f"\nword coverage >= {base.abstain_threshold}: accuracy {lexical / len(points):.4f}")
    print(f"reranker score >= {best.value}: accuracy {best.accuracy:.4f}")
    print(f"suggested setting: DOCQA_RERANK_THRESHOLD={best.value}")
    if not args.check:
        return 0

    # The pipeline answers with the configured threshold, not the one just fitted. Fail when
    # the two disagree on this set, so a model or data change can't silently leave a stale cut.
    configured = base.rerank_threshold
    if configured is None:
        print("no rerank threshold is configured to check", file=sys.stderr)
        return 1
    current = accuracy_at(configured, scores, labels)
    print(f"configured threshold {configured}: accuracy {current:.4f}")
    if current < best.accuracy:
        print(
            f"drift: the configured threshold {configured} gets {current:.4f} of {args.cases} "
            f"right, the fitted {best.value} gets {best.accuracy:.4f}. "
            "Update rerank_threshold in src/docqa/config.py.",
            file=sys.stderr,
        )
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docqa", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_cmd_serve)

    ask = sub.add_parser("ask", help="answer one question and print the JSON result")
    ask.add_argument("question")
    ask.set_defaults(func=_cmd_ask)

    ev = sub.add_parser("eval", help="score the service against the golden set")
    ev.add_argument("--cases", type=Path, default=Path("data/eval/golden.jsonl"))
    ev.add_argument("--thresholds", type=Path, default=Path("data/eval/thresholds.json"))
    ev.add_argument("--retriever", choices=[*RETRIEVERS, "all"], default="all")
    ev.add_argument(
        "--rerank",
        choices=["off", "on", "both"],
        help="score without the cross-encoder reranker, with it, or both "
        "(default: on if DOCQA_RERANKER is set, else off)",
    )
    ev.add_argument("--json", type=Path, help="write the full per-case report here")
    ev.add_argument("--gate", action="store_true", help="exit 1 if thresholds are not met")
    ev.add_argument(
        "--judge",
        choices=["none", "anthropic"],
        help="grade answers against each case's reference answer with an LLM judge; a paid "
        "API call per referenced case for each retriever and rerank pass, so 3 per case with "
        "the default --retriever all (default: DOCQA_JUDGE, else none)",
    )
    ev.set_defaults(func=_cmd_eval)

    jc = sub.add_parser(
        "judge-check",
        help="have the LLM judge grade the stored answers in judge_check.jsonl and report how "
        "often it agrees with their grades; "
        "a paid API call per answer",
    )
    jc.add_argument("--cases", type=Path, default=Path("data/eval/golden.jsonl"))
    jc.add_argument("--graded", type=Path, default=Path("data/eval/judge_check.jsonl"))
    jc.add_argument(
        "--judge", choices=["none", "anthropic"], help="default: DOCQA_JUDGE, else none"
    )
    jc.add_argument("--json", type=Path, help="write every verdict and the agreement report here")
    jc.set_defaults(func=_cmd_judge_check)

    idx = sub.add_parser(
        "index", help="build the retrieval index once and save it, or check a saved one is current"
    )
    idx.add_argument(
        "--index-dir",
        type=Path,
        help=f"where to save it (default: DOCQA_INDEX_DIR, else {DEFAULT_INDEX_DIR})",
    )
    idx.add_argument(
        "--retriever",
        choices=RETRIEVERS,
        help="which retriever's index to build (default: DOCQA_RETRIEVER)",
    )
    idx.set_defaults(func=_cmd_index)

    cv = sub.add_parser(
        "crossval",
        help="k-fold cross-validate the word-coverage answer threshold and report held-out scores",
    )
    cv.add_argument("--cases", type=Path, default=Path("data/eval/golden.jsonl"))
    cv.add_argument("--folds", type=int, default=5)
    cv.add_argument("--seed", type=int, default=0, help="seed for assigning cases to folds")
    cv.add_argument(
        "--retriever", choices=RETRIEVERS, help="default: DOCQA_RETRIEVER (hybrid unless set)"
    )
    cv.add_argument("--json", type=Path, help="write the full report, per fold and per case")
    cv.set_defaults(func=_cmd_crossval)

    cal = sub.add_parser(
        "calibrate", help="fit the reranker score threshold for answering (needs the reranker)"
    )
    cal.add_argument("--cases", type=Path, default=Path("data/eval/calibration.jsonl"))
    cal.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if the configured threshold is less accurate on this set than the fitted one",
    )
    cal.set_defaults(func=_cmd_calibrate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
