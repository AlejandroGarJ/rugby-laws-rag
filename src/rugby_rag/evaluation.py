"""Benchmark: retrieval quality (no LLM needed) and answer quality (LLM + judge).

Retrieval metrics, over the answerable questions:
* Hit@k (a.k.a. recall@k with one relevant clause): share of questions where a
  chunk containing a gold clause is in the top k.
* MRR@10: mean of 1/rank of the first relevant chunk (0 if not in the top 10).
  Rewards putting the right law first, not just somewhere in the context.

Answer metrics:
* Cites gold: the answer cites at least one gold clause.
* Correct: an LLM judge compares the answer with the reference answer.
* Faithful: the judge checks every claim is supported by the retrieved
  excerpts (the main RAG failure is answering from memory, not from context).
* Abstention: on questions the law book does not cover, the system must say
  so; on covered questions it must not refuse ("false refusals").
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .llm import LLMClient
from .models import Retrieved
from .rag import RAG, Answer, format_context

KS = (1, 3, 5, 10)
DATASET = Path("eval/dataset.yaml")


@dataclass
class Item:
    id: str
    question: str
    lang: str
    gold: list[str] = field(default_factory=list)
    answer: str = ""
    answerable: bool = True


def load_dataset(path: Path = DATASET) -> list[Item]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["items"]
    return [Item(**r) for r in raw]


def first_relevant_rank(retrieved: list[Retrieved], gold: list[str]) -> int | None:
    for r in retrieved:
        if set(r.chunk.refs) & set(gold):
            return r.rank
    return None


@dataclass
class RetrievalResult:
    config: str
    n: int
    hit: dict[int, float]
    mrr: float
    context_words: float  # average words in the top-5 chunks (what the LLM reads)
    latency_ms: float
    by_lang: dict[str, dict[str, float]]
    misses: list[str]


def eval_retrieval(
    search: Callable[[str, int], list[Retrieved]], items: list[Item], config: str
) -> RetrievalResult:
    answerable = [i for i in items if i.answerable]
    ranks: dict[str, int | None] = {}
    words: list[int] = []
    times: list[float] = []
    for item in answerable:
        t0 = time.perf_counter()
        retrieved = search(item.question, max(KS))
        times.append(time.perf_counter() - t0)
        ranks[item.id] = first_relevant_rank(retrieved, item.gold)
        words.append(sum(len(r.chunk.text.split()) for r in retrieved[:5]))

    def summary(ids: list[str]) -> dict[str, float]:
        out = {f"hit@{k}": _share(ids, lambda i, k=k: (ranks[i] or 99) <= k) for k in KS}
        out["mrr"] = round(statistics.fmean(1 / ranks[i] if ranks[i] else 0 for i in ids), 3) if ids else 0
        return out

    all_ids = [i.id for i in answerable]
    overall = summary(all_ids)
    by_lang = {
        lang: summary([i.id for i in answerable if i.lang == lang])
        for lang in sorted({i.lang for i in answerable})
    }
    return RetrievalResult(
        config=config,
        n=len(answerable),
        hit={k: overall[f"hit@{k}"] for k in KS},
        mrr=overall["mrr"],
        context_words=round(statistics.fmean(words), 0),
        latency_ms=round(1000 * statistics.median(times), 1),
        by_lang=by_lang,
        misses=[i for i in all_ids if not ranks[i] or ranks[i] > 5],
    )


def _share(ids: list[str], pred: Callable[[str], bool]) -> float:
    return round(sum(1 for i in ids if pred(i)) / len(ids), 3) if ids else 0.0


# --- answers ----------------------------------------------------------------

JUDGE_PROMPT = """You grade answers produced by a question-answering system about the rugby union laws.

You get the question, a reference answer written by a human, the law excerpts the system was given, and the system's answer (which may be in Spanish or English).

Return a JSON object, and nothing else, with:
- "correct": true if the system's answer agrees with the reference answer on the facts that matter (numbers, yes/no, sanction). Extra correct detail is fine. Wording and language do not matter.
- "faithful": true if every factual claim in the system's answer is supported by the excerpts. A claim that may be true in reality but is not in the excerpts makes it unfaithful.
- "reason": one short sentence explaining any false value."""


@dataclass
class AnswerRecord:
    id: str
    lang: str
    answerable: bool
    question: str
    answer: str
    abstained: bool
    citations: list[str]
    invalid_citations: list[str]
    cites_gold: bool | None
    correct: bool | None
    faithful: bool | None
    judge_reason: str
    latency_s: float
    retrieved: list[str] = field(default_factory=list)  # refs given to the model
    gold_retrieved: bool | None = None  # separates retrieval misses from generation errors


def judge(llm: LLMClient, item: Item, ans: Answer) -> tuple[bool | None, bool | None, str]:
    user = (
        f"<question>{item.question}</question>\n<reference>{item.answer}</reference>\n"
        f"<excerpts>\n{format_context(ans.retrieved)}\n</excerpts>\n<answer>{ans.answer}</answer>"
    )
    try:
        raw = llm.complete(JUDGE_PROMPT, user, max_tokens=2000)
    except Exception as e:  # a judge failure must not lose the whole run
        return None, None, f"judge error: {e}"
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    return data.get("correct"), data.get("faithful"), str(data.get("reason", ""))


def eval_answers(
    rag: RAG, judge_llm: LLMClient | None, items: list[Item], pause_s: float = 0.0
) -> tuple[dict, list[AnswerRecord]]:
    records: list[AnswerRecord] = []
    for item in items:
        try:
            ans = rag.ask(item.question)
        except Exception as e:  # e.g. free-tier quota exhausted: keep partial results
            print(f"{item.id}: {e}", file=sys.stderr)
            break
        correct = faithful = None
        reason = ""
        refs = [ref for r in ans.retrieved for ref in r.chunk.refs]
        if item.answerable and not ans.abstained and judge_llm is not None:
            correct, faithful, reason = judge(judge_llm, item, ans)
        records.append(
            AnswerRecord(
                id=item.id,
                lang=item.lang,
                answerable=item.answerable,
                question=item.question,
                answer=ans.answer,
                abstained=ans.abstained,
                citations=ans.citations,
                invalid_citations=ans.invalid_citations,
                cites_gold=bool(set(ans.citations) & set(item.gold)) if item.answerable else None,
                correct=correct,
                faithful=faithful,
                judge_reason=reason,
                latency_s=ans.latency_s,
                retrieved=refs,
                gold_retrieved=bool(set(refs) & set(item.gold)) if item.answerable else None,
            )
        )
        if pause_s:
            time.sleep(pause_s)  # stay under free-tier rate limits
    return summarize_answers(records), records


def summarize_answers(records: list[AnswerRecord]) -> dict:
    ans = [r for r in records if r.answerable]
    unans = [r for r in records if not r.answerable]
    answered = [r for r in ans if not r.abstained]
    judged = [r for r in answered if r.correct is not None]

    def rate(rs: list[AnswerRecord], f: Callable[[AnswerRecord], bool]) -> float | None:
        return round(sum(1 for r in rs if f(r)) / len(rs), 3) if rs else None

    return {
        "questions": len(records),
        "judged": len(judged),
        "gold_retrieved": rate(ans, lambda r: bool(r.gold_retrieved)),
        "cites_gold": rate(ans, lambda r: bool(r.cites_gold)),
        # refusals count as wrong; answers the judge could not grade are left out
        "correct": rate([r for r in ans if r.abstained or r.correct is not None], lambda r: bool(r.correct)),
        "faithful": rate(judged, lambda r: bool(r.faithful)),
        "false_refusals": rate(ans, lambda r: r.abstained),
        "abstains_when_not_covered": rate(unans, lambda r: r.abstained),
        "invalid_citations": sum(len(r.invalid_citations) for r in records),
        "median_latency_s": round(statistics.median(r.latency_s for r in records), 2) if records else None,
        "by_lang": {
            lang: {
                "correct": rate([r for r in ans if r.lang == lang], lambda r: bool(r.correct)),
                "cites_gold": rate([r for r in ans if r.lang == lang], lambda r: bool(r.cites_gold)),
            }
            for lang in sorted({r.lang for r in ans})
        },
    }


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        return asdict(o) if hasattr(o, "__dataclass_fields__") else str(o)

    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=default), encoding="utf-8")


def retrieval_table(results: list[RetrievalResult]) -> str:
    head = (
        "| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Hit@5 EN | Hit@5 ES | Words in top 5 | Latency |"
    )
    lines = [head, "|" + "---|" * 9]
    for r in results:
        en = r.by_lang.get("en", {}).get("hit@5", 0)
        es = r.by_lang.get("es", {}).get("hit@5", 0)
        lines.append(
            f"| {r.config} | {r.hit[1]:.0%} | {r.hit[3]:.0%} | {r.hit[5]:.0%} | {r.mrr:.2f} "
            f"| {en:.0%} | {es:.0%} | {r.context_words:.0f} | {r.latency_ms:.0f} ms |"
        )
    return "\n".join(lines)
