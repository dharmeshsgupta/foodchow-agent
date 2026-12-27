"""Mock data loading and RAG knowledge search (moved from notebook Cells 3-7)."""

import glob
import json
import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

import app.config as app_config

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "foodchow_kb"


def load_data(base_dir: Path | None = None) -> dict:
    root = Path(base_dir) if base_dir is not None else app_config.MOCK_DATA_DIR
    data = {}
    for path in glob.glob(str(root / "data" / "*.json")):
        with open(path, encoding="utf-8") as f:
            data[os.path.splitext(os.path.basename(path))[0]] = json.load(f)
    return data


def load_articles(base_dir: Path | None = None):
    root = Path(base_dir) if base_dir is not None else app_config.MOCK_DATA_DIR
    splitter = MarkdownHeaderTextSplitter([("##", "section")], strip_headers=False)
    articles, chunks, ids = {}, [], []
    for path in sorted(glob.glob(str(root / "knowledge" / "KB-*.md"))):
        with open(path, encoding="utf-8") as f:
            _, front, body = f.read().split("---", 2)
        meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
        articles[meta["id"]] = {
            "title": meta["title"],
            "category": meta["category"],
            "text": body.strip(),
        }
        for i, part in enumerate(splitter.split_text(body.strip())):
            chunks.append(
                Document(
                    page_content=f"{meta['title']}\n{part.page_content}",
                    metadata={"article_id": meta["id"], "category": meta["category"]},
                )
            )
            ids.append(f"{meta['id']}-{i}")
    return articles, chunks, ids


def load_questions(base_dir: Path | None = None) -> list:
    root = Path(base_dir) if base_dir is not None else app_config.MOCK_DATA_DIR
    with open(root / "eval" / "retrieval_questions.json", encoding="utf-8") as f:
        return json.load(f)


DATA = load_data()
ARTICLES, _CHUNKS, _IDS = load_articles()
QUESTIONS = load_questions()

_embeddings = None
_vectorstore = None
_min_score = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def get_vectorstore(persist_directory: Path | None = None):
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore
    embeddings = get_embeddings()
    persist_str = str(persist_directory if persist_directory is not None else app_config.CHROMA_DIR)
    existing = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=persist_str,
    )
    if len(existing.get()["ids"]) == len(_IDS):
        _vectorstore = existing
    else:
        _vectorstore = Chroma.from_documents(
            _CHUNKS,
            embeddings,
            ids=_IDS,
            collection_name=COLLECTION_NAME,
            collection_metadata={"hnsw:space": "cosine"},
            persist_directory=persist_str,
        )
    return _vectorstore


def search_kb(query: str, top_n: int = 2) -> list[dict]:
    best = {}
    for doc, distance in get_vectorstore().similarity_search_with_score(query, k=8):
        article_id = doc.metadata["article_id"]
        best[article_id] = max(best.get(article_id, -1.0), 1.0 - distance)
    ranked = sorted(best.items(), key=lambda item: item[1], reverse=True)[:top_n]
    return [
        {"id": a, "score": s, "title": ARTICLES[a]["title"], "text": ARTICLES[a]["text"]}
        for a, s in ranked
    ]


def evaluate_retrieval(questions: list | None = None):
    qs = QUESTIONS if questions is None else questions
    hits, total, right_scores, offtopic_scores = 0, 0, [], []
    for q in qs:
        found = search_kb(q["question"])
        if q["expected_id"] is None:  # off-topic test question
            offtopic_scores.append(found[0]["score"])
            continue
        total += 1
        ok = q["expected_id"] in [r["id"] for r in found]
        hits += ok
        if found[0]["id"] == q["expected_id"]:
            right_scores.append(found[0]["score"])
    min_score = (min(right_scores) + max(offtopic_scores)) / 2
    return hits, total, min_score


def get_min_score() -> float:
    global _min_score
    if _min_score is None:
        _, _, _min_score = evaluate_retrieval()
    return _min_score


def set_min_score(value: float | None):
    global _min_score
    _min_score = value


def init_rag():
    """Load the embedding model, Chroma vectorstore, and MIN_SCORE threshold."""
    get_vectorstore()
    return get_min_score()
