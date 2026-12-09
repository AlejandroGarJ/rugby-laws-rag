from rugby_rag.evaluation import AnswerRecord, Item, eval_retrieval, summarize_answers
from rugby_rag.models import Chunk, Retrieved


def make(refs_by_rank):
    return [
        Retrieved(Chunk(refs, "x", "t", "text", 1), 1.0, i) for i, refs in enumerate(refs_by_rank, start=1)
    ]


def test_hit_at_k_and_mrr():
    items = [
        Item("a", "qa", "en", gold=["1.1"]),
        Item("b", "qb", "es", gold=["2.2"]),
        Item("c", "qc", "en", answerable=False),
    ]
    results = {"qa": make([["1.1"]]), "qb": make([["9.9"], ["9.8"], ["2.1", "2.2"]])}
    r = eval_retrieval(lambda q, k: results[q], items, "test")
    assert r.n == 2
    assert r.hit[1] == 0.5 and r.hit[3] == 1.0
    assert r.mrr == round((1 + 1 / 3) / 2, 3)
    assert r.by_lang["es"]["hit@1"] == 0.0


def record(**kw):
    base = dict(
        id="x",
        lang="en",
        answerable=True,
        question="q",
        answer="a",
        abstained=False,
        citations=[],
        invalid_citations=[],
        cites_gold=True,
        correct=True,
        faithful=True,
        judge_reason="",
        latency_s=1.0,
    )
    return AnswerRecord(**{**base, **kw})


def test_answer_summary_counts_refusals_as_wrong():
    s = summarize_answers(
        [
            record(),
            record(abstained=True, correct=None, faithful=None, cites_gold=False),
            record(answerable=False, abstained=True, cites_gold=None, correct=None),
            record(answerable=False, abstained=False, cites_gold=None, correct=None),
        ]
    )
    assert s["correct"] == 0.5
    assert s["false_refusals"] == 0.5
    assert s["abstains_when_not_covered"] == 0.5
    assert s["faithful"] == 1.0
