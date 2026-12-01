"""Command line entry point: `docqa serve`, `docqa ask`, `docqa eval`."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from docqa.config import RetrieverKind, Settings

RETRIEVERS: tuple[RetrieverKind, ...] = ("bm25", "dense", "hybrid")


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from docqa.api import create_app

    uvicorn.run(create_app(Settings()), host=args.host, port=args.port)
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from docqa.service import QAService

    service = QAService.from_settings(Settings())
    answer = asyncio.run(service.ask(args.question))
    print(answer.model_dump_json(indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from docqa.eval.dataset import load_cases, load_thresholds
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

    reports: list[EvalReport] = []
    for kind in kinds:
        for rerank in passes:
            settings = base.model_copy(update={"retriever": kind, "reranker": "none"})
            service = QAService.from_settings(settings, reranker=reranker if rerank else None)
            reports.append(asyncio.run(run_eval(service, cases)))

    print(f"{len(cases)} cases from {args.cases}\n")
    print(render_table(reports))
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


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from docqa.eval.calibrate import choose_threshold, collect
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
    best = choose_threshold([p.relevance for p in points], labels)
    lexical = sum((p.coverage >= base.abstain_threshold) == p.answerable for p in points)
    print(f"\nword coverage >= {base.abstain_threshold}: accuracy {lexical / len(points):.4f}")
    print(f"reranker score >= {best.value}: accuracy {best.accuracy:.4f}")
    print(f"suggested setting: DOCQA_RERANK_THRESHOLD={best.value}")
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
    ev.set_defaults(func=_cmd_eval)

    cal = sub.add_parser(
        "calibrate", help="fit the reranker score threshold for answering (needs the reranker)"
    )
    cal.add_argument("--cases", type=Path, default=Path("data/eval/calibration.jsonl"))
    cal.set_defaults(func=_cmd_calibrate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
