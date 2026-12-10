from dataclasses import dataclass, field

from rugby_rag.models import Chunk, Retrieved
from rugby_rag.rag import NO_ANSWER, RAG, answer_language, parse_citations
from rugby_rag.retrieval import rrf


@dataclass
class FakeLLM:
    replies: list[str]
    model: str = "fake"
    prompts: list[tuple[str, str]] = field(default_factory=list)

    def complete(self, system, user, *, max_tokens=1500):
        self.prompts.append((system, user))
        return self.replies.pop(0)


@dataclass
class FakeRetriever:
    chunks: list[Chunk]
    queries: list[str] = field(default_factory=list)

    def search_many(self, queries, k):
        self.queries.extend(queries)
        return [Retrieved(c, 1.0, i) for i, c in enumerate(self.chunks[:k], start=1)]


YELLOW = Chunk(
    ["9.29", "9.30"], "9", "Law 9 · Foul play › Yellow and red cards", "9.29 ... 10 minutes ...", 60
)


def test_answer_with_valid_and_invalid_citations():
    llm = FakeLLM(["Ten minutes [9.29]. Second yellow means red [9.29, 9.30]. See also [14.1]."])
    ans = RAG(FakeRetriever([YELLOW]), llm).ask("How long is a yellow card?")
    assert ans.citations == ["9.29", "9.30"]
    assert ans.invalid_citations == ["14.1"]
    assert not ans.abstained
    system, user = llm.prompts[0]
    assert "ONLY the law excerpts" in system
    assert "<question>How long is a yellow card?</question>" in user
    assert "9.29 ... 10 minutes" in user


def test_lenticular_brackets_are_read_as_citations():
    llm = FakeLLM(["Ten minutes 【9.29】."])
    ans = RAG(FakeRetriever([YELLOW]), llm).ask("How long is a yellow card?")
    assert ans.citations == ["9.29"]
    assert ans.answer == "Ten minutes [9.29]."


def test_abstention_marker_is_detected_and_removed():
    llm = FakeLLM([f"{NO_ANSWER} The laws provided do not cover that."])
    ans = RAG(FakeRetriever([YELLOW]), llm).ask("Who won the 2023 World Cup?")
    assert ans.abstained
    assert NO_ANSWER not in ans.answer
    assert ans.citations == []


def test_query_rewrite_is_used_for_search():
    llm = FakeLLM(["yellow card suspension duration", "Diez minutos [9.29]."])
    retriever = FakeRetriever([YELLOW])
    ans = RAG(retriever, llm, rewrite_query=True).ask("¿Cuánto dura una amarilla?")
    assert retriever.queries == ["¿Cuánto dura una amarilla?", "yellow card suspension duration"]
    assert ans.search_query == "yellow card suspension duration"
    assert ans.citations == ["9.29"]


def test_parse_citations_tolerates_law_prefix_and_case():
    valid, invalid = parse_citations(
        "See [Law 9.29] and [definitions: advantage]", {"9.29", "Definitions: Advantage"}
    )
    assert valid == ["9.29", "Definitions: Advantage"]
    assert invalid == []


def test_rrf_rewards_agreement():
    a = Chunk(["1.1"], "1", "t", "a", 1)
    b = Chunk(["1.2"], "1", "t", "b", 1)
    c = Chunk(["1.3"], "1", "t", "c", 1)
    fused = rrf({"vector": [a, b, c], "keyword": [b, c]})
    assert [r.chunk.refs[0] for r in fused] == ["1.2", "1.3", "1.1"]
    assert fused[0].sources == {"vector": 2, "keyword": 1}


def test_answer_language():
    assert answer_language("¿Cuánto dura una tarjeta amarilla?") == "Spanish"
    assert answer_language("Puede un jugador volver al campo") == "Spanish"
    assert answer_language("Who won the 2023 Rugby World Cup?") == "English"
    assert answer_language("How long is a yellow card?") == "English"


def test_rewrite_can_use_its_own_model():
    llm = FakeLLM(["Diez minutos [9.29]."])
    small = FakeLLM(["yellow card suspension duration"], model="small")
    ans = RAG(FakeRetriever([YELLOW]), llm, rewrite_llm=small, rewrite_query=True).ask("¿Amarilla?")
    assert ans.search_query == "yellow card suspension duration"
    assert len(small.prompts) == 1 and len(llm.prompts) == 1


def test_variation_excerpts_are_marked():
    from rugby_rag.models import Chunk, Retrieved
    from rugby_rag.rag import format_context

    std = Chunk(["9.29"], "9", "Law 9", "9.29 Ten minutes.", 60)
    sevens = Chunk(["Sevens 9.29"], "Sevens 9", "Sevens variations › Law 9", "Sevens 9.29 Two minutes.", 130)
    ctx = format_context([Retrieved(std, 1.0, 1, {}), Retrieved(sevens, 0.9, 2, {})])
    assert 'page="60">' in ctx
    assert 'variation="Sevens only"' in ctx
