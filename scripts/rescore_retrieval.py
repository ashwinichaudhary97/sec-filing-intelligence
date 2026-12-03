import json
import statistics
from pathlib import Path

from sec_filing_intelligence.benchmark import load_benchmark
from sec_filing_intelligence.evaluation import evaluate_question

ROOT = Path(__file__).resolve().parents[1]

METHODS = (
    "dense",
    "hybrid",
    "hybrid_rerank",
    "filtered_hybrid",
    "filtered_hybrid_rerank",
)

METRICS = (
    "recall_at_5",
    "recall_at_10",
    "mrr_at_10",
    "complete_evidence_at_5",
)


def main():
    questions = {
        q["question_id"]: q
        for q in load_benchmark(ROOT / "data/benchmark/dev.jsonl", "dev")
    }

    comparison = []

    for method in METHODS:
        name = f"{method}_baseline_v1"

        summary_path = ROOT / "results" / f"{name}.json"
        original = json.loads(summary_path.read_text(encoding="utf-8"))

        details_path = ROOT / "data/processed/evaluation" / f"{name}.jsonl"

        rows = [
            json.loads(line)
            for line in details_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        if len(rows) != len(questions) or {row["question_id"] for row in rows} != set(
            questions
        ):
            raise RuntimeError(f"Invalid records: {method}")

        scored = []

        for row in rows:
            question = questions[row["question_id"]]
            row["metrics"] = evaluate_question(question, row["results"])

            if question["answerable"]:
                scored.append(row["metrics"])

        if len(scored) != 34:
            raise RuntimeError("Answerable question count mismatch")

        metrics = {key: statistics.mean(row[key] for row in scored) for key in METRICS}

        corrected = {
            **original,
            "evaluation_version": "v2",
            "evidence_matching": "strict_markdown_normalized_passage",
            "rescored_from": name,
            "metrics": metrics,
        }

        output = ROOT / "results" / f"{name}_eval_v2.json"
        output.write_text(
            json.dumps(corrected, indent=2) + "\n",
            encoding="utf-8",
        )

        details_output = details_path.with_name(f"{name}_eval_v2.jsonl")

        with details_output.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

        comparison.append(
            {
                "method": method,
                "old_recall5": original["metrics"]["recall_at_5"],
                "new_recall5": metrics["recall_at_5"],
                "recall10": metrics["recall_at_10"],
                "mrr10": metrics["mrr_at_10"],
                "complete5": metrics["complete_evidence_at_5"],
            }
        )

    print("\n========== CORRECTED RETRIEVAL RESULTS ==========")

    for row in comparison:
        print(
            f"{row['method']:25s} "
            f"Recall@5: {row['old_recall5']:.2%} -> "
            f"{row['new_recall5']:.2%} | "
            f"Recall@10: {row['recall10']:.2%} | "
            f"MRR: {row['mrr10']:.4f} | "
            f"Complete@5: {row['complete5']:.2%}"
        )

    print("\nAll five original results preserved.")
    print("RESCORING COMPLETED")


if __name__ == "__main__":
    main()
