"""RAG over Brazilian national parks.

Retrieval: Sentence Transformers embeddings stored in Qdrant.
Generation: any OpenAI-compatible chat endpoint (Llamafile locally, or OpenAI).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from openai import OpenAI
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

DATA_PATH = Path(__file__).parent / "data" / "brazil_national_parks.json"
COLLECTION = "brazil_national_parks"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Defaults point at a local Llamafile server (http://127.0.0.1:8080).
# Override them to use OpenAI or any other OpenAI-compatible endpoint.
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1")
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "sk-no-key-required")
LLM_MODEL = os.getenv("LLM_MODEL", "LLaMA_CPP")

SYSTEM_PROMPT = (
    "You are a travel guide specialised in Brazilian national parks. "
    "Recommend parks using ONLY the parks listed in the context. "
    "Name the park, say why it fits the request and the best time to visit. "
    "If none of the parks fit, say so. Keep the answer short."
)


def load_parks(path: Path = DATA_PATH) -> list[dict]:
    """Load the dataset as a list of dictionaries."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def park_to_text(park: dict) -> str:
    """The text that gets embedded for each park."""
    return (
        f"{park['name']} ({park['state']}, {park['region']}). "
        f"Biome: {park['biome']}. {park['description']} "
        f"Activities: {park['activities']}. Best time: {park['best_time']}."
    )


class ParksRAG:
    def __init__(self, parks: list[dict] | None = None, qdrant_location: str = ":memory:"):
        self.parks = parks if parks is not None else load_parks()
        self.encoder = SentenceTransformer(EMBEDDING_MODEL)
        self.qdrant = QdrantClient(qdrant_location)
        self.llm = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
        self._index()

    def _index(self) -> None:
        vectors = self.encoder.encode([park_to_text(p) for p in self.parks])
        if self.qdrant.collection_exists(COLLECTION):
            self.qdrant.delete_collection(COLLECTION)
        self.qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(
                size=len(vectors[0]),  # 384 for all-MiniLM-L6-v2
                distance=models.Distance.COSINE,
            ),
        )
        self.qdrant.upload_points(
            collection_name=COLLECTION,
            points=[
                models.PointStruct(id=idx, vector=vector.tolist(), payload=park)
                for idx, (park, vector) in enumerate(zip(self.parks, vectors))
            ],
        )

    def search(self, query: str, limit: int = 3, region: str | None = None) -> list[dict]:
        """Semantic search, optionally filtered by region (e.g. 'North', 'South')."""
        query_filter = None
        if region:
            query_filter = models.Filter(
                must=[models.FieldCondition(key="region", match=models.MatchValue(value=region))]
            )
        hits = self.qdrant.query_points(
            collection_name=COLLECTION,
            query=self.encoder.encode(query).tolist(),
            query_filter=query_filter,
            limit=limit,
        ).points
        return [{**hit.payload, "score": round(hit.score, 3)} for hit in hits]

    def ask(self, question: str, limit: int = 3, region: str | None = None) -> dict:
        """Retrieve the most relevant parks and ask the LLM to answer from them."""
        results = self.search(question, limit=limit, region=region)
        context = "\n".join(f"- {park_to_text(p)}" for p in results)
        completion = self.llm.chat.completions.create(
            model=LLM_MODEL,
            # Instructions, context and question go in one user message: small local models
            # such as Phi-2 are not chat-tuned and sometimes echo a separate system prompt.
            messages=[
                {
                    "role": "user",
                    "content": f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:",
                },
            ],
            temperature=0.2,
            max_tokens=300,
        )
        answer = completion.choices[0].message.content.strip()
        answer = answer.removeprefix("Answer:").strip()  # small models sometimes echo the label
        return {"answer": answer, "sources": results}
