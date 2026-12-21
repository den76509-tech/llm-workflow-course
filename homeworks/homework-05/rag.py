"""Local multilingual dense RAG over synthetic customer-service policies."""

from __future__ import annotations

import json
import math
import re
import sys
import time
import os
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
POLICY_FILE = ROOT / "homeworks" / "homework-03" / "data" / "policies.json"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def tokenize(text: str) -> list[str]:
    stopwords = {"что", "как", "для", "при", "можно", "какой", "какая", "какие", "если", "нужно", "делать", "или", "это", "в", "с", "по", "на", "и", "о", "об", "ли"}
    words = re.findall(r"[a-zа-яё0-9]+", text.lower())
    return [word[:5] if len(word) > 5 else word for word in words if word not in stopwords]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    category: str
    title: str
    text: str


def build_chunks() -> list[Chunk]:
    policies = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
    chunks = []
    for policy in policies:
        sections = [
            f"{policy['title']}. {policy['text']}",
            f"{policy['title']}. Срок ответа SLA {policy['sla_hours']} часов. Разрешено: {', '.join(policy['allowed_actions'])}.",
            f"{policy['title']}. Запрещено: {', '.join(policy['prohibited_actions'])}.",
        ]
        for number, text in enumerate(sections, 1):
            chunks.append(Chunk(f"{policy['policy_id']}-{number}", policy["policy_id"], policy["category"], policy["title"], text))
    return chunks


class PolicyRAG:
    def __init__(self) -> None:
        from fastembed import TextEmbedding
        self.chunks = build_chunks()
        self.encoder = TextEmbedding(model_name=MODEL)
        self.vectors = np.stack(list(self.encoder.embed([c.text for c in self.chunks])))
        self.vectors /= np.maximum(np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-12)
        self.counts = [Counter(tokenize(c.text)) for c in self.chunks]
        df = Counter(term for counts in self.counts for term in counts)
        self.idf = {term: math.log(1 + (len(self.chunks)-freq+0.5)/(freq+0.5)) for term, freq in df.items()}

    def retrieve(self, query: str, *, config: str = "baseline", category: str | None = None, k: int = 3) -> tuple[list[dict[str, Any]], float]:
        started = time.perf_counter()
        if config not in ("baseline", "hybrid", "metadata", "hybrid_metadata"):
            raise ValueError("Unknown configuration")
        qvec = next(self.encoder.query_embed(query))
        qvec = qvec / max(np.linalg.norm(qvec), 1e-12)
        dense = self.vectors @ qvec
        terms = tokenize(query)
        lexical = np.array([sum(self.idf.get(t, 0) * f/(f+1.2) for t, f in ((t, counts[t]) for t in terms) if f) for counts in self.counts])
        if lexical.max() > 0:
            lexical /= lexical.max()
        scores = dense.copy()
        if config in ("hybrid", "hybrid_metadata"):
            scores = 0.65 * dense + 0.35 * lexical
        if config in ("metadata", "hybrid_metadata") and category:
            scores = np.where(np.array([c.category == category for c in self.chunks]), scores, -100.0)
        indices = np.argsort(-scores)[:k]
        hits = [{"chunk_id": self.chunks[i].chunk_id, "doc_id": self.chunks[i].doc_id,
                 "category": self.chunks[i].category, "text": self.chunks[i].text,
                 "score": round(float(scores[i]), 4)} for i in indices if scores[i] > -10]
        return hits, time.perf_counter() - started

    def answer(self, query: str, hits: list[dict[str, Any]], *, threshold: float = 0.25) -> dict[str, Any]:
        consensus = len(hits) > 1 and hits[0]["doc_id"] == hits[1]["doc_id"]
        if not hits or hits[0]["score"] < threshold or (hits[0]["score"] < 0.4 and not consensus):
            return {"answer": "В базе знаний нет подтверждённого ответа на этот вопрос.", "sources": [], "abstained": True}
        selected = [h for h in hits if h["doc_id"] == hits[0]["doc_id"]]
        context = "\n".join(f"[{h['chunk_id']}] {h['text']}" for h in selected)
        return {"answer": f"По найденным регламентам:\n{context}", "sources": [h["chunk_id"] for h in selected], "abstained": False}


def make_model_prompt(query: str, hits: list[dict[str, Any]]) -> list[dict[str, str]]:
    context = "\n".join(f"[{h['chunk_id']}] {h['text']}" for h in hits)
    return [
        {"role": "system", "content": "Кратко ответь на вопрос по-русски только по контексту. Назови конкретный факт и укажи ID использованного фрагмента в квадратных скобках, например [P-BILL-01-2]. Если контекст не отвечает на вопрос, честно откажись."},
        {"role": "user", "content": f"Вопрос: {query}\n\nКонтекст:\n{context}"},
    ]


def generate_llm_answer(query: str, hits: list[dict[str, Any]], *, model: str = "openrouter/free") -> dict[str, Any]:
    """Optional live generation; cite only retrieved chunk IDs."""
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is required for live generation")
    consensus = len(hits) > 1 and hits[0]["doc_id"] == hits[1]["doc_id"]
    if not hits or hits[0]["score"] < 0.25 or (hits[0]["score"] < 0.4 and not consensus):
        return {"answer": "В базе знаний нет подтверждённого ответа на этот вопрос.", "sources": [], "verified": True, "abstained": True}
    allowed = {hit["chunk_id"] for hit in hits}
    payload = json.dumps({"model": model, "messages": make_model_prompt(query, hits), "temperature": 0}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=90) as response:
        data = json.loads(response.read().decode("utf-8"))
    answer = data["choices"][0]["message"]["content"]
    cited = set(re.findall(r"P-[A-Z]+-\d+-\d+", answer))
    if not cited or not cited <= allowed:
        return {"answer": "Ответ модели не прошёл проверку источников; нужна ручная проверка.", "sources": [], "verified": False}
    return {"answer": answer, "sources": sorted(cited), "verified": True, "usage": data.get("usage", {})}


def retrieval_metrics(hits: list[dict[str, Any]], relevant: list[str], k: int = 3) -> dict[str, float]:
    ids = [h["doc_id"] for h in hits[:k]]
    relevant_set = set(relevant)
    if not relevant_set:
        return {"hit": 0.0, "recall": 0.0, "precision": 0.0, "mrr": 0.0}
    found = relevant_set & set(ids)
    rank = next((i + 1 for i, doc_id in enumerate(ids) if doc_id in relevant_set), None)
    return {"hit": float(bool(found)), "recall": len(found)/len(relevant_set),
            "precision": sum(x in relevant_set for x in ids)/max(len(ids), 1),
            "mrr": 1/rank if rank else 0.0}
