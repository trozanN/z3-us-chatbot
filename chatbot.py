from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from openai import OpenAI


EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = max(start + 1, end - overlap)
    return chunks


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    left_array = np.asarray(left, dtype=float)
    right_array = np.asarray(right, dtype=float)
    if left_array.ndim != 1 or right_array.ndim != 1:
        raise ValueError("vectors must be one-dimensional")
    if left_array.size == 0 or left_array.size != right_array.size:
        raise ValueError("vectors must have the same non-zero size")

    denominator = float(np.linalg.norm(left_array) * np.linalg.norm(right_array))
    if denominator == 0:
        return 0.0
    return float(np.dot(left_array, right_array) / denominator)


@dataclass
class SearchResult:
    text: str
    score: float
    source_number: int


class DocumentChatbot:
    def __init__(self, api_key: str, chat_model: str = CHAT_MODEL):
        if not api_key:
            raise ValueError("An OpenAI API key is required")
        self.client = OpenAI(api_key=api_key)
        self.chat_model = chat_model
        self.chunks: list[str] = []
        self.embeddings: list[list[float]] = []

    def index(self, text: str) -> int:
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("The document contains no readable text")

        response = self.client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=chunks,
        )
        self.chunks = chunks
        self.embeddings = [item.embedding for item in response.data]
        return len(chunks)

    def search(self, question: str, limit: int = 4) -> list[SearchResult]:
        if not self.chunks:
            raise ValueError("Index a document before asking questions")

        response = self.client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=question,
        )
        question_embedding = response.data[0].embedding
        ranked = sorted(
            (
                cosine_similarity(question_embedding, document_embedding),
                index,
                chunk,
            )
            for index, (document_embedding, chunk) in enumerate(
                zip(self.embeddings, self.chunks)
            )
        )
        ranked.reverse()

        return [
            SearchResult(
                text=chunk,
                score=score,
                source_number=index + 1,
            )
            for score, index, chunk in ranked[:limit]
        ]

    def answer(self, question: str, history: Iterable[dict[str, str]] | None = None) -> tuple[str, list[SearchResult]]:
        results = self.search(question)
        context = "\n\n".join(
            f"[Source {result.source_number}]\n{result.text}"
            for result in results
        )
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "You are a helpful document assistant. Answer only from the "
                    "provided context. If the answer is not present, say that "
                    "you cannot find it in the document. Cite relevant source "
                    "numbers in your answer."
                ),
            }
        ]
        if history:
            messages.extend(
                {"role": message["role"], "content": message["content"]}
                for message in history[-6:]
                if message["role"] in {"user", "assistant"}
            )
        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}",
            }
        )

        response = self.client.chat.completions.create(
            model=self.chat_model,
            messages=messages,
            temperature=0,
        )
        return response.choices[0].message.content or "", results
