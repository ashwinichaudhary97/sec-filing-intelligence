import hashlib
import json
import statistics
import sys
import time
from getpass import getpass
from pathlib import Path
from urllib.parse import urlparse

from evaluate_candidate_pool import evidence_ranks
from qdrant_client import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sec_filing_intelligence.benchmark import load_benchmark  # noqa: E402
from sec_filing_intelligence.evaluation import evaluate_question  # noqa: E402
from sec_filing_intelligence.retrieval import TemporalHybridRetriever  # noqa: E402

EXPECTED_HASH = "a12f39bbf3a67d63e2c1ab85f3a846df89ef7775c37add1d23fd067be9c94a5c"

CONFIGS = {
    "default": models.FusionQuery(fusion=models.Fusion.RRF),
    "dense_emphasis": models.RrfQuery(rrf=models.Rrf(weights=[1.0, 0.5])),
    "bm25_emphasis": models.RrfQuery(rrf=models.Rrf(weights=[0.5, 1.0])),
    "k5": models.RrfQuery(rrf=models.Rrf(k=5)),
}


def main():
    benchmark = ROOT / "data/benchmark/dev.jsonl"
    benchmark_hash = hashlib.sha256(benchmark.read_bytes()).hexdigest()

    if benchmark_hash != EXPECTED_HASH:
        raise RuntimeError("Benchmark hash mismatch")

    questions = [q for q in load_benchmark(benchmark, "dev") if q["answerable"]]

    if len(questions) != 34:
        raise RuntimeError("Unexpected question count")

    manifest = json.loads(
        (ROOT / "data/manifests/chunks_v2.json").read_text(encoding="utf-8")
    )

    url = input("Enter Qdrant cluster HTTPS endpoint: ").strip()
    parsed = urlparse(url)

    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or not parsed.hostname.endswith(".cloud.qdrant.io")
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
    ):
        raise ValueError("Invalid Qdrant endpoint")

    key = getpass("Enter Qdrant database API key: ")

    if not key.strip():
        raise ValueError("Empty API key")

    retriever = TemporalHybridRetriever(url, key, ROOT / "configs/embedding.toml")

    retriever.collection = "sec_filings_v2"

    outputs = {name: [] for name in CONFIGS}

    try:
        info = retriever.client.get_collection(retriever.collection)
        metadata = info.config.metadata or {}

        if metadata.get("corpus_version") != "v2":
            raise RuntimeError("Corpus version mismatch")

        if metadata.get("chunks_sha256") != manifest["chunks_sha256"]:
            raise RuntimeError("Corpus hash mismatch")

        count = retriever.client.count(retriever.collection, exact=True).count

        if count != manifest["final_chunks"]:
            raise RuntimeError("Collection count mismatch")

        retriever.retrieve("Financial filing retrieval warmup", limit=50)

        for index, question in enumerate(questions, 1):
            text = question["question"]
            scope = retriever.scope_extractor(text)

            dense = retriever.embed_query(text)
            sparse = next(retriever.sparse_model.query_embed(text))

            sparse_vector = models.SparseVector(
                indices=sparse.indices.tolist(),
                values=sparse.values.tolist(),
            )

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

            prefetch = [
                models.Prefetch(
                    query=dense.tolist(),
                    using="dense",
                    filter=query_filter,
                    limit=50,
                ),
                models.Prefetch(
                    query=sparse_vector,
                    using="bm25",
                    filter=query_filter,
                    limit=50,
                ),
            ]

            for name, fusion in CONFIGS.items():
                started = time.perf_counter()

                points = retriever.client.query_points(
                    collection_name=retriever.collection,
                    prefetch=prefetch,
                    query=fusion,
                    limit=50,
                    with_payload=True,
                    with_vectors=False,
                ).points

                elapsed = (time.perf_counter() - started) * 1000

                results = [
                    {
                        "rank": rank,
                        "point_id": str(point.id),
                        "score": point.score,
                        "payload": point.payload,
                    }
                    for rank, point in enumerate(points, 1)
                ]

                if not 1 <= len(results) <= 50:
                    raise RuntimeError("Invalid candidate count")

                if len({r["point_id"] for r in results}) != len(results):
                    raise RuntimeError("Duplicate candidates")

                for result in results:
                    payload = result["payload"]

                    if scope.tickers:
                        if payload["ticker"] not in scope.tickers:
                            raise RuntimeError("Company filter violation")

                    if scope.fiscal_years:
                        if payload["fiscal_year"] not in scope.fiscal_years:
                            raise RuntimeError("Year filter violation")

                metrics = evaluate_question(question, results)

                ranks = evidence_ranks(question, results)

                for depth in (20, 50):
                    metrics[f"recall_at_{depth}"] = sum(
                        rank is not None and rank <= depth for rank in ranks.values()
                    ) / len(ranks)

                outputs[name].append(
                    {
                        "question_id": question["question_id"],
                        "category": question["category"],
                        "metrics": metrics,
                        "results": results,
                        "search_ms": elapsed,
                    }
                )

            print(
                f"{index:02d}/34 | {question['question_id']} | "
                "All four configurations completed",
                flush=True,
            )

    finally:
        retriever.close()

    details_dir = ROOT / "data/processed/evaluation"
    details_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "corpus_version": "v2",
        "chunks_sha256": manifest["chunks_sha256"],
        "benchmark_sha256": benchmark_hash,
        "evaluation_version": "v2",
        "evidence_matching": "strict_markdown_normalized_passage",
        "candidate_limit": 50,
        "prefetch_limit": 50,
        "answerable_questions": len(questions),
        "configurations": {},
    }

    for name, rows in outputs.items():
        metrics = {
            metric: statistics.mean(row["metrics"][metric] for row in rows)
            for metric in (
                "recall_at_5",
                "recall_at_10",
                "recall_at_20",
                "recall_at_50",
                "mrr_at_10",
                "complete_evidence_at_5",
            )
        }

        summary["configurations"][name] = {
            "query": CONFIGS[name].model_dump(exclude_none=True),
            "metrics": metrics,
            "mean_search_ms": statistics.mean(row["search_ms"] for row in rows),
        }

        path = details_dir / f"rrf_{name}_v2.jsonl"

        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    output = ROOT / "results/rrf_tuning_v2.json"

    output.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n========== RRF TUNING RESULTS ==========")

    for name, config in summary["configurations"].items():
        m = config["metrics"]

        print(
            f"{name:16s} | "
            f"R@5: {m['recall_at_5']:.2%} | "
            f"R@10: {m['recall_at_10']:.2%} | "
            f"R@20: {m['recall_at_20']:.2%} | "
            f"R@50: {m['recall_at_50']:.2%}"
        )

    print("\n" + json.dumps(summary, indent=2))
    print("Saved:", output)


if __name__ == "__main__":
    main()
