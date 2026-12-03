import argparse
import hashlib
import json
import statistics
import sys
from getpass import getpass
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sec_filing_intelligence.benchmark import load_benchmark  # noqa: E402
from sec_filing_intelligence.evaluation import evaluate_question  # noqa: E402
from sec_filing_intelligence.retrieval import DenseRetriever, HybridRetriever  # noqa: E402


def main():
    from sec_filing_intelligence.retrieval import (
        BalancedHybridRetriever,
        FilteredHybridRetriever,
        FilteredRerankedRetriever,
        RerankedRetriever,
        TemporalHybridRetriever,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=[
            "dense",
            "hybrid",
            "hybrid_rerank",
            "filtered_hybrid",
            "filtered_hybrid_rerank",
            "temporal_hybrid",
            "balanced_hybrid",
        ],
        default="dense",
    )
    args = parser.parse_args()
    method = args.method

    retriever_class = {
        "dense": DenseRetriever,
        "hybrid": HybridRetriever,
        "hybrid_rerank": RerankedRetriever,
        "filtered_hybrid": FilteredHybridRetriever,
        "filtered_hybrid_rerank": FilteredRerankedRetriever,
        "temporal_hybrid": TemporalHybridRetriever,
        "balanced_hybrid": BalancedHybridRetriever,
    }[method]
    benchmark = ROOT / "data/benchmark/dev.jsonl"

    expected_hash = "a12f39bbf3a67d63e2c1ab85f3a846df89ef7775c37add1d23fd067be9c94a5c"

    actual_hash = hashlib.sha256(benchmark.read_bytes()).hexdigest()

    if actual_hash != expected_hash:
        raise RuntimeError("Benchmark hash mismatch")

    questions = load_benchmark(benchmark, "dev")

    if len(questions) != 40:
        raise RuntimeError("Unexpected benchmark size")

    url = input("Enter Qdrant cluster HTTPS endpoint: ").strip()
    parsed = urlparse(url)

    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or not parsed.hostname.endswith(".cloud.qdrant.io")
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Invalid Qdrant Cloud endpoint")

    key = getpass("Enter Qdrant database API key: ")

    if not key.strip():
        raise ValueError("API key cannot be empty")

    retriever = retriever_class(
        url,
        key,
        ROOT / "configs/embedding.toml",
    )

    rows = []

    try:
        if retriever.client.count(retriever.collection, exact=True).count != 28185:
            raise RuntimeError("Collection count mismatch")

        retriever.retrieve("Financial filing retrieval warmup")

        for index, question in enumerate(questions, start=1):
            response = retriever.retrieve(question["question"], limit=10)
            if hasattr(retriever, "scope_extractor"):
                scope = retriever.scope_extractor(question["question"])

                for result in response["results"]:
                    payload = result["payload"]

                    if scope.tickers and payload["ticker"] not in scope.tickers:
                        raise RuntimeError("Company filter violation")

                    if (
                        scope.fiscal_years
                        and payload["fiscal_year"] not in scope.fiscal_years
                    ):
                        raise RuntimeError("Filing-year filter violation")

                response["retrieval_scope"] = {
                    "tickers": list(scope.tickers),
                    "fiscal_years": list(scope.fiscal_years),
                }

            metrics = evaluate_question(question, response["results"])

            rows.append(
                {
                    "question_id": question["question_id"],
                    "category": question["category"],
                    "answerable": question["answerable"],
                    "metrics": metrics,
                    **response,
                }
            )

            score = f"{metrics['recall_at_5']:.2%}" if metrics is not None else "N/A"

            print(
                f"{index:02d}/40 | "
                f"{question['question_id']} | "
                f"Recall@5: {score} | "
                f"{response['latency_ms']['total']:.2f} ms",
                flush=True,
            )

    finally:
        retriever.close()

    scored = [row["metrics"] for row in rows if row["metrics"] is not None]

    if len(scored) != 34:
        raise RuntimeError("Unexpected answerable count")

    summary = {
        "version": "v1",
        "method": method,
        "metadata_filtering": hasattr(retriever, "scope_extractor"),
        "temporal_filtering": method in {"temporal_hybrid", "balanced_hybrid"},
        "balanced_retrieval": method == "balanced_hybrid",
        "evaluation_version": "v2",
        "evidence_matching": "strict_markdown_normalized_passage",
        "benchmark_sha256": actual_hash,
        "questions": len(rows),
        "answerable": len(scored),
        "unanswerable": len(rows) - len(scored),
        "top_k": 10,
        "prefetch_limit": 20 if method != "dense" else None,
        "fusion": "rrf" if method != "dense" else None,
        "metrics": {
            metric: statistics.mean(row[metric] for row in scored)
            for metric in [
                "recall_at_5",
                "recall_at_10",
                "mrr_at_10",
                "complete_evidence_at_5",
            ]
        },
        "mean_latency_ms": {
            metric: statistics.mean(row["latency_ms"][metric] for row in rows)
            for metric in ["embedding", "search", "total"]
        },
    }

    if method in {"hybrid_rerank", "filtered_hybrid_rerank"}:
        summary["reranker"] = {
            "model_id": retriever.MODEL_ID,
            "revision": retriever.reranker_revision,
            "candidate_limit": retriever.CANDIDATE_LIMIT,
            "batch_size": retriever.BATCH_SIZE,
            "max_sequence_length": 512,
            "device": "cpu",
        }

        summary["mean_latency_ms"]["reranking"] = statistics.mean(
            row["latency_ms"]["reranking"] for row in rows
        )

    output = ROOT / "results"
    output.mkdir(exist_ok=True)

    (output / f"{method}_baseline_v1.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    details = ROOT / "data/processed/evaluation"
    details.mkdir(parents=True, exist_ok=True)

    with (details / f"{method}_baseline_v1.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n========== BASELINE RESULTS ==========")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: results/{method}_baseline_v1.json")


if __name__ == "__main__":
    main()
