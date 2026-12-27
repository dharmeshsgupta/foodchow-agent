import math
from langchain_core.embeddings import Embeddings

import app.rag as rag


class FakeEmbeddings(Embeddings):
    """Deterministic local embeddings for testing Chroma + search_kb without model downloads."""

    def _vec(self, text: str) -> list[float]:
        dims = 64
        v = [0.0] * dims
        for word in text.lower().split():
            v[sum(ord(c) for c in word) % dims] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def test_articles_chunks_and_questions_loaded():
    assert len(rag.ARTICLES) == 19
    assert len(rag._CHUNKS) == 76
    assert len(rag.QUESTIONS) == 20
    assert set(rag.DATA.keys()) >= {"restaurants", "outlets", "orders", "payments", "printers", "kds", "menus", "pos_terminals", "users"}


def test_search_kb_and_evaluate_retrieval_with_fake_embeddings(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "_embeddings", FakeEmbeddings())
    monkeypatch.setattr(rag, "_vectorstore", None)
    monkeypatch.setattr(rag, "_min_score", None)

    vs = rag.get_vectorstore(persist_directory=tmp_path / "chroma_test")
    assert len(vs.get()["ids"]) == 76

    results = rag.search_kb("kitchen printer offline", top_n=2)
    assert len(results) == 2
    assert all({"id", "score", "title", "text"} <= set(r.keys()) for r in results)

    hits, total, min_score = rag.evaluate_retrieval()
    assert total == 18
    assert 0 <= hits <= total
    assert isinstance(min_score, float)

    monkeypatch.setattr(rag, "_vectorstore", None)
    monkeypatch.setattr(rag, "_embeddings", None)
    monkeypatch.setattr(rag, "_min_score", None)

