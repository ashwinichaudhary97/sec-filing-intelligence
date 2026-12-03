import time
import tomllib
from pathlib import Path

import numpy as np
import torch
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from sec_filing_intelligence.scope import (
    extract_scope,
    extract_temporal_scope,
)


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


class HybridRetriever(DenseRetriever):
    def __init__(self, url, api_key, config_path):
        super().__init__(url, api_key, config_path)

        from fastembed import SparseTextEmbedding

        self.sparse_model = SparseTextEmbedding(
            model_name="Qdrant/bm25",
            threads=2,
        )

    def retrieve(self, question, limit=10):
        from qdrant_client import models

        started = time.perf_counter()

        dense = self.embed_query(question)

        sparse = next(self.sparse_model.query_embed(question.strip()))

        sparse_vector = models.SparseVector(
            indices=sparse.indices.tolist(),
            values=sparse.values.tolist(),
        )

        embedded = time.perf_counter()

        candidate_limit = max(20, limit)

        points = self.client.query_points(
            collection_name=self.collection,
            prefetch=[
                models.Prefetch(
                    query=dense.tolist(),
                    using="dense",
                    limit=candidate_limit,
                ),
                models.Prefetch(
                    query=sparse_vector,
                    using="bm25",
                    limit=candidate_limit,
                ),
            ],
            query=models.FusionQuery(
                fusion=models.Fusion.RRF,
            ),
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


class RerankedRetriever(HybridRetriever):
    MODEL_ID = "BAAI/bge-reranker-base"
    CANDIDATE_LIMIT = 20
    BATCH_SIZE = 2

    def __init__(self, url, api_key, config_path):
        from sentence_transformers import CrossEncoder

        super().__init__(url, api_key, config_path)

        self.reranker_revision = "2cfc18c9415c912f9d8155881c133215df768a70"

        if not self.reranker_revision:
            raise RuntimeError("Unable to resolve model revision")

        print("Reranker:", self.MODEL_ID)
        print("Revision:", self.reranker_revision)

        self.reranker = CrossEncoder(
            self.MODEL_ID,
            revision=self.reranker_revision,
            device="cpu",
            max_length=512,
            trust_remote_code=False,
        )
        self.reranker.eval()

    def retrieve(self, question, limit=10):
        if not 1 <= limit <= self.CANDIDATE_LIMIT:
            raise ValueError("Invalid reranking result limit")

        response = super().retrieve(
            question,
            limit=self.CANDIDATE_LIMIT,
        )

        candidates = response["results"]

        if not candidates:
            response["latency_ms"]["reranking"] = 0.0
            return response

        limit = min(limit, len(candidates))

        started = time.perf_counter()

        ranked = self.reranker.rank(
            question,
            [candidate["payload"]["embedding_text"] for candidate in candidates],
            top_k=limit,
            batch_size=self.BATCH_SIZE,
            show_progress_bar=False,
        )

        results = []

        for rank, item in enumerate(ranked, start=1):
            candidate = candidates[item["corpus_id"]]
            score = float(item["score"])

            if not np.isfinite(score):
                raise RuntimeError("Invalid reranker score")

            results.append(
                {
                    **candidate,
                    "hybrid_rank": candidate["rank"],
                    "hybrid_score": candidate["score"],
                    "rank": rank,
                    "score": score,
                }
            )

        if len(results) != limit:
            raise RuntimeError("Unexpected reranking result count")

        rerank_ms = (time.perf_counter() - started) * 1000

        response["results"] = results
        response["latency_ms"]["reranking"] = rerank_ms
        response["latency_ms"]["total"] += rerank_ms

        return response


class FilteredHybridRetriever(HybridRetriever):
    scope_extractor = staticmethod(extract_scope)

    def search_scope(self, dense, sparse_vector, scope, limit):
        from qdrant_client import models

        conditions = []

        if scope.tickers:
            conditions.append(
                models.FieldCondition(
                    key="ticker",
                    match=models.MatchAny(any=list(scope.tickers)),
                )
            )

        if scope.fiscal_years:
            conditions.append(
                models.FieldCondition(
                    key="fiscal_year",
                    match=models.MatchAny(any=list(scope.fiscal_years)),
                )
            )

        query_filter = models.Filter(must=conditions) if conditions else None

        return self.client.query_points(
            collection_name=self.collection,
            prefetch=[
                models.Prefetch(
                    filter=query_filter,
                    query=dense.tolist(),
                    using="dense",
                    limit=max(20, limit),
                ),
                models.Prefetch(
                    filter=query_filter,
                    query=sparse_vector,
                    using="bm25",
                    limit=max(20, limit),
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        ).points

    def search(self, dense, sparse_vector, scope, limit):
        return self.search_scope(dense, sparse_vector, scope, limit)

    def retrieve(self, question, limit=10):
        from qdrant_client import models

        if limit < 1:
            raise ValueError("Result limit must be positive")

        started = time.perf_counter()
        scope = self.scope_extractor(question)
        dense = self.embed_query(question)
        sparse = next(self.sparse_model.query_embed(question.strip()))

        sparse_vector = models.SparseVector(
            indices=sparse.indices.tolist(),
            values=sparse.values.tolist(),
        )

        embedded = time.perf_counter()
        points = self.search(dense, sparse_vector, scope, limit)
        finished = time.perf_counter()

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


class FilteredRerankedRetriever(RerankedRetriever, FilteredHybridRetriever):
    pass


class TemporalHybridRetriever(FilteredHybridRetriever):
    """Hybrid retrieval with requested fiscal-year filters."""

    scope_extractor = staticmethod(extract_temporal_scope)


class BalancedHybridRetriever(TemporalHybridRetriever):
    """Allocate retrieval results across requested filing scopes."""

    def search(self, dense, sparse_vector, scope, limit):
        from itertools import zip_longest

        from sec_filing_intelligence.scope import RetrievalScope

        ticker_groups = [(ticker,) for ticker in scope.tickers] or [()]
        year_groups = [(year,) for year in scope.fiscal_years] or [()]

        scopes = [
            RetrievalScope(tickers=tickers, fiscal_years=years)
            for tickers in ticker_groups
            for years in year_groups
        ]

        if len(scopes) == 1 or len(scopes) > limit:
            return super().search(dense, sparse_vector, scope, limit)

        groups = [
            self.search_scope(dense, sparse_vector, group, limit) for group in scopes
        ]

        results = []
        seen = set()

        for round_results in zip_longest(*groups):
            for point in round_results:
                if point is None or point.id in seen:
                    continue

                seen.add(point.id)
                results.append(point)

                if len(results) == limit:
                    return results

        return results


class FocusedHybridRetriever(TemporalHybridRetriever):
    """Retrieve candidates using focused company-year queries."""

    def retrieve(self, question, limit=50):
        from itertools import zip_longest

        from qdrant_client import models

        from sec_filing_intelligence.query_planning import plan_queries

        started = time.perf_counter()
        plans = plan_queries(question, candidate_limit=limit)

        embedding_ms = 0.0
        search_ms = 0.0
        groups = []

        for group_id, plan in enumerate(plans):
            before = time.perf_counter()

            dense = self.embed_query(plan.text)
            sparse = next(self.sparse_model.query_embed(plan.text.strip()))

            sparse_vector = models.SparseVector(
                indices=sparse.indices.tolist(),
                values=sparse.values.tolist(),
            )

            embedded = time.perf_counter()
            embedding_ms += (embedded - before) * 1000

            points = self.search_scope(
                dense,
                sparse_vector,
                plan.scope,
                plan.candidate_limit,
            )

            search_ms += (time.perf_counter() - embedded) * 1000

            group = []

            for point in points:
                payload = point.payload

                if plan.scope.tickers:
                    if payload["ticker"] not in plan.scope.tickers:
                        raise RuntimeError("Company filter violation")

                if plan.scope.fiscal_years:
                    if payload["fiscal_year"] not in plan.scope.fiscal_years:
                        raise RuntimeError("Year filter violation")

                group.append(
                    {
                        "point_id": str(point.id),
                        "score": point.score,
                        "payload": payload,
                        "focused_query": plan.text,
                        "scope_group": group_id,
                    }
                )

            groups.append(group)

        results = []
        seen = set()

        for batch in zip_longest(*groups):
            for candidate in batch:
                if candidate is None:
                    continue

                point_id = candidate["point_id"]

                if point_id in seen:
                    continue

                seen.add(point_id)

                results.append(
                    {
                        **candidate,
                        "rank": len(results) + 1,
                    }
                )

        if len(results) > limit:
            raise RuntimeError("Candidate budget exceeded")

        return {
            "results": results,
            "query_count": len(plans),
            "query_plan": [
                {
                    "text": plan.text,
                    "tickers": list(plan.scope.tickers),
                    "fiscal_years": list(plan.scope.fiscal_years),
                    "candidate_limit": plan.candidate_limit,
                }
                for plan in plans
            ],
            "latency_ms": {
                "embedding": embedding_ms,
                "search": search_ms,
                "total": (time.perf_counter() - started) * 1000,
            },
        }


class FinalRetriever(RerankedRetriever, TemporalHybridRetriever):
    """Selected development retrieval configuration."""

    CANDIDATE_LIMIT = 50

    def __init__(self, url, api_key, config_path):
        super().__init__(url, api_key, config_path)
        self.collection = "sec_filings_v2"

    def retrieve(self, question, limit=5):
        if not 1 <= limit <= self.CANDIDATE_LIMIT:
            raise ValueError("Invalid retrieval limit")
        return super().retrieve(question, limit=limit)
