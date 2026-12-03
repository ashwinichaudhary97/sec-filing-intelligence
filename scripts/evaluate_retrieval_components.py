import hashlib
import json
import statistics
import sys
from getpass import getpass
from pathlib import Path
from urllib.parse import urlparse

from qdrant_client import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sec_filing_intelligence.benchmark import load_benchmark  # noqa: E402
from sec_filing_intelligence.evaluation import supports_location  # noqa: E402
from sec_filing_intelligence.retrieval import TemporalHybridRetriever  # noqa: E402

DEPTHS = (5, 10, 20, 50)
METHODS = ("dense", "bm25", "hybrid")
BENCHMARK_HASH = "a12f39bbf3a67d63e2c1ab85f3a846df89ef7775c37add1d23fd067be9c94a5c"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def build_filter(scope):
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

    return models.Filter(must=conditions) if conditions else None


def evaluate(question, points, scope):
    require(
        len({point.id for point in points}) == len(points),
        "Duplicate results",
    )

    for point in points:
        payload = point.payload
        require(payload is not None, "Missing payload")

        if scope.tickers:
            require(
                payload["ticker"] in scope.tickers,
                "Company filter violation",
            )

        if scope.fiscal_years:
            require(
                payload["fiscal_year"] in scope.fiscal_years,
                "Year filter violation",
            )

    ranks = {}

    for unit in question["gold_evidence"]:
        ranks[unit["unit_id"]] = next(
            (
                rank
                for rank, point in enumerate(points, start=1)
                if any(
                    supports_location(point.payload, location)
                    for location in unit["locations"]
                )
            ),
            None,
        )

    require(bool(ranks), "Missing evidence units")

    metrics = {}

    for depth in DEPTHS:
        matched = sum(rank is not None and rank <= depth for rank in ranks.values())
        metrics[f"recall_at_{depth}"] = matched / len(ranks)
        metrics[f"complete_at_{depth}"] = float(matched == len(ranks))

    return {
        "evidence_ranks": ranks,
        "metrics": metrics,
        "results": [
            {
                "rank": rank,
                "point_id": str(point.id),
                "score": point.score,
                "payload": point.payload,
            }
            for rank, point in enumerate(points, start=1)
        ],
    }


def main():
    benchmark = ROOT / "data/benchmark/dev.jsonl"
    actual_hash = hashlib.sha256(benchmark.read_bytes()).hexdigest()
    require(actual_hash == BENCHMARK_HASH, "Benchmark hash mismatch")

    questions = [q for q in load_benchmark(benchmark, "dev") if q["answerable"]]

    require(len(questions) == 34, "Unexpected question count")
    require(
        sum(len(q["gold_evidence"]) for q in questions) == 51,
        "Unexpected evidence count",
    )

    manifest = json.loads(
        (ROOT / "data/manifests/chunks_v2.json").read_text(encoding="utf-8")
    )

    url = input("Enter Qdrant cluster HTTPS endpoint: ").strip()
    parsed = urlparse(url)

    require(
        parsed.scheme == "https"
        and parsed.hostname
        and parsed.hostname.endswith(".cloud.qdrant.io")
        and not parsed.username
        and not parsed.password
        and parsed.path in ("", "/")
        and not parsed.query
        and not parsed.fragment,
        "Invalid Qdrant endpoint",
    )

    key = getpass("Enter Qdrant database API key: ")
    require(bool(key.strip()), "Empty API key")

    retriever = TemporalHybridRetriever(url, key, ROOT / "configs/embedding.toml")
    retriever.collection = "sec_filings_v2"
    rows = []

    try:
        client = retriever.client
        collection = retriever.collection

        require(
            client.count(collection, exact=True).count == 28211,
            "Collection count mismatch",
        )

        info = client.get_collection(collection)
        metadata = info.config.metadata or {}

        require(
            metadata.get("corpus_version") == "v2",
            "Collection version mismatch",
        )
        require(
            metadata.get("chunks_sha256") == manifest["chunks_sha256"],
            "Collection chunk hash mismatch",
        )

        retriever.retrieve("Financial filing retrieval warmup", limit=50)

        for index, question in enumerate(questions, start=1):
            text = question["question"]
            scope = retriever.scope_extractor(text)
            query_filter = build_filter(scope)

            dense = retriever.embed_query(text)
            sparse = next(retriever.sparse_model.query_embed(text.strip()))
            sparse_vector = models.SparseVector(
                indices=sparse.indices.tolist(),
                values=sparse.values.tolist(),
            )

            dense_points = client.query_points(
                collection_name=collection,
                query=dense.tolist(),
                using="dense",
                query_filter=query_filter,
                limit=50,
                with_payload=True,
                with_vectors=False,
            ).points

            sparse_points = client.query_points(
                collection_name=collection,
                query=sparse_vector,
                using="bm25",
                query_filter=query_filter,
                limit=50,
                with_payload=True,
                with_vectors=False,
            ).points

            hybrid_points = retriever.search(dense, sparse_vector, scope, 50)

            results = {
                method: evaluate(question, points, scope)
                for method, points in (
                    ("dense", dense_points),
                    ("bm25", sparse_points),
                    ("hybrid", hybrid_points),
                )
            }

            rows.append(
                {
                    "question_id": question["question_id"],
                    "category": question["category"],
                    "methods": results,
                }
            )

            scores = " | ".join(
                f"{method}: {results[method]['metrics']['recall_at_5']:.1%}"
                for method in METHODS
            )

            print(f"{index:02d}/34 | {question['question_id']} | {scores}")

    finally:
        retriever.close()

    summary = {
        "corpus_version": "v2",
        "chunks_sha256": manifest["chunks_sha256"],
        "benchmark_sha256": actual_hash,
        "answerable_questions": len(rows),
        "evidence_units": 51,
        "temporal_filters": True,
        "candidate_limit": 50,
        "methods": {},
    }

    print("\n========== COMPONENT COMPARISON ==========")

    for method in METHODS:
        metrics = {
            metric: statistics.mean(
                row["methods"][method]["metrics"][metric] for row in rows
            )
            for metric in rows[0]["methods"][method]["metrics"]
        }

        summary["methods"][method] = metrics

        print(f"\n{method.upper()}")

        for depth in DEPTHS:
            print(f"Recall@{depth}: {metrics[f'recall_at_{depth}']:.2%}")

    print("\n========== EVIDENCE RANK COMPARISON ==========")

    promoted = 0
    suppressed = 0
    unchanged = 0

    for row in rows:
        methods = row["methods"]

        for unit, hybrid_rank in methods["hybrid"]["evidence_ranks"].items():
            dense_rank = methods["dense"]["evidence_ranks"][unit]
            sparse_rank = methods["bm25"]["evidence_ranks"][unit]

            best = min(dense_rank or 51, sparse_rank or 51)
            fused = hybrid_rank or 51

            if fused < best:
                promoted += 1
            elif fused > best:
                suppressed += 1
            else:
                unchanged += 1

            if fused > 5 and best <= 5:
                print(
                    f"{row['question_id']}/{unit}: "
                    f"dense={dense_rank}, "
                    f"bm25={sparse_rank}, hybrid={hybrid_rank}"
                )

    summary["fusion_rank_comparison"] = {
        "better_than_best_component": promoted,
        "worse_than_best_component": suppressed,
        "equal_to_best_component": unchanged,
    }

    print(f"\nPromoted: {promoted}")
    print(f"Suppressed: {suppressed}")
    print(f"Unchanged: {unchanged}")

    output = ROOT / "results/retrieval_components_v2.json"
    details = ROOT / "data/processed/evaluation/retrieval_components_v2.jsonl"

    output.parent.mkdir(parents=True, exist_ok=True)
    details.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    with details.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\nSummary: {output}")
    print(f"Details: {details}")
    print("RETRIEVAL COMPONENT EVALUATION PASSED")


if __name__ == "__main__":
    main()
