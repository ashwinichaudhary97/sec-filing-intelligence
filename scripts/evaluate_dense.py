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
from sec_filing_intelligence.retrieval import DenseRetriever  # noqa: E402


def main():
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

    retriever = DenseRetriever(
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
        "method": "dense",
        "evidence_matching": "strict_normalized_passage",
        "benchmark_sha256": actual_hash,
        "questions": len(rows),
        "answerable": len(scored),
        "unanswerable": len(rows) - len(scored),
        "top_k": 10,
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

    output = ROOT / "results"
    output.mkdir(exist_ok=True)

    (output / "dense_baseline_v1.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    details = ROOT / "data/processed/evaluation"
    details.mkdir(parents=True, exist_ok=True)

    with (details / "dense_baseline_v1.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n========== BASELINE RESULTS ==========")
    print(json.dumps(summary, indent=2))
    print("\nSaved: results/dense_baseline_v1.json")


if __name__ == "__main__":
    main()
