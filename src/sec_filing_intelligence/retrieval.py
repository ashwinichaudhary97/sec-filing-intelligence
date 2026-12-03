import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


class DenseRetriever:
    def __init__(self, url, api_key, config_path):
        self.config = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))

        torch.set_num_threads(4)

        self.model = SentenceTransformer(
            self.config["model_id"],
            revision=self.config["revision"],
            device="cpu",
            trust_remote_code=False,
        )
        self.model.eval()

        if self.model.get_embedding_dimension() != 384:
            raise RuntimeError("Embedding dimension mismatch")

        if self.model.max_seq_length != 512:
            raise RuntimeError("Sequence length mismatch")

        if self.model.default_prompt_name is not None:
            raise RuntimeError("Unexpected default prompt")

        if any(p.dtype != torch.float32 for p in self.model.parameters()):
            raise RuntimeError("Model precision mismatch")

        self.client = QdrantClient(
            url=url,
            api_key=api_key,
            timeout=60,
            prefer_grpc=False,
        )

        self.collection = "sec_filings_v1"

    def embed_query(self, question):
        if not question.strip():
            raise ValueError("Empty question")

        text = self.config["query_instruction"] + question.strip()

        tokens = self.model.tokenizer(
            text,
            truncation=False,
            add_special_tokens=True,
        )["input_ids"]

        if len(tokens) > self.config["max_sequence_tokens"]:
            raise ValueError("Query exceeds token limit")

        vector = self.model.encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            precision="float32",
        )[0]

        if (
            vector.shape != (384,)
            or vector.dtype != np.float32
            or not np.isfinite(vector).all()
            or not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-5, rtol=0)
        ):
            raise RuntimeError("Invalid query embedding")

        return vector

    def retrieve(self, question, limit=10):
        started = time.perf_counter()
        vector = self.embed_query(question)
        embedded = time.perf_counter()

        points = self.client.query_points(
            collection_name=self.collection,
            query=vector.tolist(),
            using="dense",
            limit=limit,
            with_payload=True,
            with_vectors=False,
        ).points

        finished = time.perf_counter()

        if len(points) != limit:
            raise RuntimeError("Unexpected result count")

        return {
            "results": [
                {
                    "rank": rank,
                    "point_id": str(point.id),
                    "score": point.score,
                    "payload": point.payload,
                }
                for rank, point in enumerate(points, start=1)
            ],
            "latency_ms": {
                "embedding": (embedded - started) * 1000,
                "search": (finished - embedded) * 1000,
                "total": (finished - started) * 1000,
            },
        }

    def close(self):
        self.client.close()
