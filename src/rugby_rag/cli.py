"""Command line: rugby-rag download | ingest | ask | eval | clauses."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .chunking import STRATEGIES
from .config import get_settings
from .retrieval import MODES


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rugby-rag", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("download", help="download the official law book PDF into data/")

    pc = sub.add_parser("clauses", help="parse the law book and print the clauses as JSON lines")
    pc.add_argument("--source", type=Path, default=Path("data/laws-2026-en.pdf"))

    pt = sub.add_parser("text", help="print the text extracted from the PDF (to debug the parser)")
    pt.add_argument("--source", type=Path, default=Path("data/laws-2026-en.pdf"))
    pt.add_argument("--engine", default="pdfium")

    pi = sub.add_parser("ingest", help="parse, chunk, embed and store the law book")
    pi.add_argument("--source", type=Path, default=Path("data/laws-2026-en.pdf"))
    pi.add_argument("--strategy", choices=[*STRATEGIES, "all"], default="law")
    pi.add_argument("--embedding-model", default=None, help="default: EMBEDDING_MODEL")
    pi.add_argument(
        "--if-missing", action="store_true", help="do nothing if the collection exists (used at deploy time)"
    )

    pa = sub.add_parser("ask", help="answer a question")
    pa.add_argument("question")
    pa.add_argument("--collection", default=None)
    pa.add_argument("--mode", choices=MODES, default=None)
    pa.add_argument(
        "--rewrite", action=argparse.BooleanOptionalAction, default=None, help="default: REWRITE_QUERY"
    )
    pa.add_argument("--show-context", action="store_true")

    pe = sub.add_parser("eval", help="run the benchmark")
    pe.add_argument("what", choices=["retrieval", "answers"])
    pe.add_argument("--collections", default=None, help="comma-separated (default: all, retrieval only)")
    pe.add_argument("--modes", default="hybrid,vector,keyword", help="retrieval modes to compare")
    pe.add_argument(
        "--rewrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="retrieval: also test query rewriting; answers: default REWRITE_QUERY",
    )
    pe.add_argument("--limit", type=int, default=0, help="only the first N questions")
    pe.add_argument("--offset", type=int, default=0, help="skip the first N questions (resume a run)")
    pe.add_argument("--judge-model", default=None, help="default: JUDGE_MODEL or LLM_MODEL")
    pe.add_argument("--pause", type=float, default=0.0, help="seconds between questions (rate limits)")
    pe.add_argument("--out", type=Path, default=None)

    args = p.parse_args(argv)
    return {
        "download": _download,
        "text": _text,
        "clauses": _clauses,
        "ingest": _ingest,
        "ask": _ask,
        "eval": _eval,
    }[args.cmd](args)


def _download(args) -> int:
    from .ingest import download

    path = download()
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


def _text(args) -> int:
    from .parse import pdf_to_text

    print(pdf_to_text(args.source, args.engine))
    return 0


def _clauses(args) -> int:
    from .parse import load_clauses

    for c in load_clauses(args.source):
        print(json.dumps(asdict(c), ensure_ascii=False))
    return 0


def _ingest(args) -> int:
    from .embeddings import get_embedder
    from .ingest import collection_name, download, ingest
    from .store import Store

    s = get_settings()
    store = Store(s.direct_database_url)  # schema + bulk load: direct connection
    model = args.embedding_model or s.embedding_model
    strategies = STRATEGIES if args.strategy == "all" else (args.strategy,)
    if args.if_missing:
        store.init_schema()
        strategies = tuple(st for st in strategies if store.collection(collection_name(st, model)) is None)
        if not strategies:
            print("Already ingested, nothing to do.")
            return 0
    if not args.source.exists():
        print(f"{args.source} not found, downloading the law book...")
        download(dest=args.source)
    embedder = get_embedder(model)
    for strategy in strategies:
        r = ingest(store, embedder, args.source, strategy=strategy)
        print(f"{r.collection}: {r.clauses} clauses -> {r.chunks} chunks in {r.seconds}s")
    return 0


def _ask(args) -> int:
    from .factory import build_rag

    rag = build_rag(collection=args.collection, mode=args.mode, rewrite_query=args.rewrite)
    ans = rag.ask(args.question)
    print(ans.answer)
    print(
        f"\nCited: {', '.join(ans.citations) or '-'}"
        + (f"  (invalid: {ans.invalid_citations})" if ans.invalid_citations else "")
    )
    if ans.search_query != args.question:
        print(f"Search query: {ans.search_query}")
    print(f"{ans.model} · {ans.latency_s}s {ans.timings}")
    if args.show_context:
        for r in ans.retrieved:
            print(f"\n#{r.rank} [{r.chunk.citation}] {r.chunk.title} (p. {r.chunk.page}) {r.sources}")
            print(r.chunk.text[:400])
    return 0


def _eval(args) -> int:
    from . import evaluation as ev

    s = get_settings()
    items = ev.load_dataset()
    items = items[args.offset :]
    if args.limit:
        items = items[: args.limit]
    stamp = time.strftime("%Y%m%d-%H%M%S")

    if args.what == "retrieval":
        from .factory import build_retriever, rewrite_llm_from_settings
        from .store import Store

        names = (
            args.collections.split(",")
            if args.collections
            else [c.name for c in Store(s.database_url).collections()]
        )
        results = []
        rewriter = None
        if args.rewrite:  # None or False: no LLM needed for the retrieval benchmark
            from .rag import REWRITE_PROMPT

            llm = rewrite_llm_from_settings(s)
            cache: dict[str, str] = {}

            def rewriter(q: str) -> str:
                if q not in cache:
                    cache[q] = llm.complete(REWRITE_PROMPT, q, max_tokens=800).strip() or q
                    if args.pause:
                        time.sleep(args.pause)
                return cache[q]

        for name in names:
            for mode in args.modes.split(","):
                retriever = build_retriever(s, collection=name, mode=mode)
                results.append(ev.eval_retrieval(retriever.search, items, f"{name} · {mode}"))
                print(results[-1].config, results[-1].hit, results[-1].mrr, file=sys.stderr)
                if rewriter:
                    variants = {
                        "rewrite": lambda q, k, r=retriever: r.search(rewriter(q), k),
                        "original + rewrite": lambda q, k, r=retriever: r.search_many([q, rewriter(q)], k),
                    }
                    for label, search in variants.items():
                        results.append(ev.eval_retrieval(search, items, f"{name} · {mode} · {label}"))
                        print(results[-1].config, results[-1].hit, results[-1].mrr, file=sys.stderr)
        print(ev.retrieval_table(results))
        ev.save(args.out or Path(f"eval/results/retrieval-{stamp}.json"), {"results": results})
        return 0

    from .factory import build_rag, llm_from_settings

    rag = build_rag(s, rewrite_query=args.rewrite)
    judge_name = args.judge_model or s.judge_model or s.llm_model
    summary, records = ev.eval_answers(rag, llm_from_settings(s, judge_name), items, pause_s=args.pause)
    summary.update(
        model=rag.llm.model,
        judge=judge_name,
        collection=s.collection,
        mode=s.retrieval_mode,
        rewrite=args.rewrite,
        top_k=s.top_k,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for r in records:
        ok = r.correct if r.answerable else r.abstained
        flag = "?? " if ok is None and not r.abstained else ("OK " if ok else "XX ")
        found = (
            ""
            if not r.answerable
            else ("gold retrieved" if r.gold_retrieved else f"gold NOT retrieved, got {r.retrieved}")
        )
        print(
            f"{flag}{r.id}: {r.answer[:110]!r} cited={r.citations} {found} {r.judge_reason}",
            file=sys.stderr,
        )
    ev.save(args.out or Path(f"eval/results/answers-{stamp}.json"), {"summary": summary, "records": records})
    return 0


if __name__ == "__main__":
    sys.exit(main())
