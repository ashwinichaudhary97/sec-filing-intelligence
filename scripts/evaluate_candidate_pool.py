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
from sec_filing_intelligence.evaluation import supports_location  # noqa: E402
from sec_filing_intelligence.retrieval import (  # noqa: E402
    FocusedHybridRetriever,
    TemporalHybridRetriever,
)

DEPTHS = (5, 10, 20, 50)
EXPECTED_HASH = "a12f39bbf3a67d63e2c1ab85f3a846df89ef7775c37add1d23fd067be9c94a5c"


def evidence_ranks(question, results):
    ranks = {}

    for unit in question["gold_evidence"]:
        ranks[unit["unit_id"]] = next(
            (
                result["rank"]
                for result in results
                if any(
                    supports_location(result["payload"], location)
                    for location in unit["locations"]
                )
            ),
            None,
        )

    return ranks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-version", choices=["v1", "v2"], default="v1")
    parser.add_argument(
        "--method",
        choices=["temporal_hybrid", "focused_hybrid"],
        default="temporal_hybrid",
    )
    args = parser.parse_args()
    method = args.method
    output_prefix = (
        "focused_candidate_pool" if method == "focused_hybrid" else "candidate_pool"
    )
    corpus_version = args.corpus_version

    manifest = json.loads(
        (ROOT / f"data/manifests/chunks_{corpus_version}.json").read_text(
            encoding="utf-8"
        )
    )

    if manifest["version"] != corpus_version:
        raise RuntimeError("Corpus version mismatch")

    expected_count = manifest["final_chunks"]

    benchmark = ROOT / "data/benchmark/dev.jsonl"
    actual_hash = hashlib.sha256(benchmark.read_bytes()).hexdigest()

    if actual_hash != EXPECTED_HASH:
        raise RuntimeError("Benchmark hash mismatch")

    questions = load_benchmark(benchmark, "dev")
    questions = [q for q in questions if q["answerable"]]

    if len(questions) != 34:
        raise RuntimeError("Unexpected answerable question count")

    url = input("Enter Qdrant cluster HTTPS endpoint: ").strip()
    parsed = urlparse(url)

    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or not parsed.hostname.endswith(".cloud.qdrant.io")
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Invalid Qdrant endpoint")

    key = getpass("Enter Qdrant database API key: ")

    if not key.strip():
        raise ValueError("Empty API key")

    retriever_class = (
        FocusedHybridRetriever
        if method == "focused_hybrid"
        else TemporalHybridRetriever
    )

    retriever = retriever_class(
        url,
        key,
        ROOT / "configs/embedding.toml",
    )

    retriever.collection = f"sec_filings_{corpus_version}"

    print("Target collection:", retriever.collection)

    rows = []

    try:
        count = retriever.client.count(retriever.collection, exact=True).count

        if count != expected_count:
            raise RuntimeError("Collection count mismatch")

        info = retriever.client.get_collection(retriever.collection)
        metadata = info.config.metadata or {}

        if metadata.get("corpus_version") != corpus_version:
            raise RuntimeError("Collection version mismatch")

        if metadata.get("chunks_sha256") != manifest["chunks_sha256"]:
            raise RuntimeError("Collection corpus hash mismatch")

        retriever.retrieve(
            "Financial filing retrieval warmup",
            limit=50,
        )

        for index, question in enumerate(questions, start=1):
            response = retriever.retrieve(
                question["question"],
                limit=50,
            )

            results = response["results"]

            if not 1 <= len(results) <= 50:
                raise RuntimeError("Invalid candidate count")

            if method == "focused_hybrid":
                plans = response["query_plan"]

                if sum(p["candidate_limit"] for p in plans) != 50:
                    raise RuntimeError("Invalid candidate allocation")

                for result in results:
                    plan = plans[result["scope_group"]]

                    if result["focused_query"] != plan["text"]:
                        raise RuntimeError("Focused query mismatch")
            scope = retriever.scope_extractor(question["question"])

            if len({r["point_id"] for r in results}) != len(results):
                raise RuntimeError("Duplicate retrieval results")

            for result in results:
                payload = result["payload"]

                if scope.tickers and payload["ticker"] not in scope.tickers:
                    raise RuntimeError("Company filter violation")

                if (
                    scope.fiscal_years
                    and payload["fiscal_year"] not in scope.fiscal_years
                ):
                    raise RuntimeError("Year filter violation")

            ranks = evidence_ranks(question, results)

            if not ranks:
                raise RuntimeError("Missing gold evidence units")

            metrics = {}

            for depth in DEPTHS:
                matched = sum(
                    rank is not None and rank <= depth for rank in ranks.values()
                )

                metrics[f"recall_at_{depth}"] = matched / len(ranks)
                metrics[f"complete_at_{depth}"] = float(matched == len(ranks))

            rows.append(
                {
                    "question_id": question["question_id"],
                    "category": question["category"],
                    "evidence_ranks": ranks,
                    "metrics": metrics,
                    "result_count": len(results),
                    **response,
                }
            )

            print(
                f"{index:02d}/34 | {question['question_id']} | "
                f"R@5: {metrics['recall_at_5']:.1%} | "
                f"R@10: {metrics['recall_at_10']:.1%} | "
                f"R@20: {metrics['recall_at_20']:.1%} | "
                f"R@50: {metrics['recall_at_50']:.1%}",
                flush=True,
            )

    finally:
        retriever.close()

    summary = {
        "method": method,
        "corpus_version": corpus_version,
        "chunks_sha256": manifest["chunks_sha256"],
        "evaluation_version": "v2",
        "evidence_matching": "strict_markdown_normalized_passage",
        "benchmark_sha256": actual_hash,
        "answerable_questions": len(rows),
        "prefetch_limit": 50,
        "candidate_limit": 50,
        "metrics": {
            metric: statistics.mean(row["metrics"][metric] for row in rows)
            for metric in rows[0]["metrics"]
        },
        "mean_latency_ms": {
            metric: statistics.mean(row["latency_ms"][metric] for row in rows)
            for metric in ("embedding", "search", "total")
        },
        "total_evidence_units": sum(len(row["evidence_ranks"]) for row in rows),
        "unretrieved_evidence_units": sum(
            rank is None for row in rows for rank in row["evidence_ranks"].values()
        ),
    }

    output = ROOT / f"results/{output_prefix}_{corpus_version}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    details = ROOT / f"data/processed/evaluation/{output_prefix}_{corpus_version}.jsonl"
    details.parent.mkdir(parents=True, exist_ok=True)

    with details.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n========== CANDIDATE POOL RESULTS ==========")

    for depth in DEPTHS:
        recall = summary["metrics"][f"recall_at_{depth}"]
        complete = summary["metrics"][f"complete_at_{depth}"]

        print(
            f"Depth {depth:2d} | "
            f"Recall: {recall:.2%} | "
            f"Complete evidence: {complete:.2%}"
        )

    print("\n" + json.dumps(summary, indent=2))
    print("\nSaved:", output)


if __name__ == "__main__":
    main()
