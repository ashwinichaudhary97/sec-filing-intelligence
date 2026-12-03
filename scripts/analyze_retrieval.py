import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sec_filing_intelligence.benchmark import load_benchmark  # noqa: E402
from sec_filing_intelligence.evaluation import supports_location  # noqa: E402
from sec_filing_intelligence.scope import extract_scope  # noqa: E402

METHODS = (
    "dense",
    "hybrid",
    "hybrid_rerank",
    "filtered_hybrid",
    "filtered_hybrid_rerank",
)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    questions = load_benchmark(ROOT / "data/benchmark/dev.jsonl", "dev")

    runs = {}

    for method in METHODS:
        path = ROOT / "data/processed/evaluation" / f"{method}_baseline_v1.jsonl"
        rows = read_jsonl(path)
        runs[method] = {row["question_id"]: row for row in rows}

        if len(rows) != 40 or set(runs[method]) != {
            q["question_id"] for q in questions
        }:
            raise RuntimeError(f"Invalid evaluation records: {method}")

    answerable = [q for q in questions if q["answerable"]]

    scopes = {q["question_id"]: extract_scope(q["question"]) for q in questions}

    print("\n========== METADATA COVERAGE ==========")

    scope_summary = {}

    for label, subset in (
        ("All questions", questions),
        ("Answerable questions", answerable),
    ):
        selected = [scopes[q["question_id"]] for q in subset]

        counts = {
            "questions": len(subset),
            "company_filters": sum(bool(s.tickers) for s in selected),
            "year_filters": sum(bool(s.fiscal_years) for s in selected),
            "both_filters": sum(bool(s.tickers and s.fiscal_years) for s in selected),
            "no_filters": sum(not s.tickers and not s.fiscal_years for s in selected),
        }

        scope_summary[label] = counts
        print(label, json.dumps(counts))

    print("\n========== CATEGORY RECALL@5 ==========")

    categories = defaultdict(list)

    for q in answerable:
        categories[q["category"]].append(q["question_id"])

    category_metrics = {}

    for category, ids in sorted(categories.items()):
        values = {
            method: statistics.mean(
                runs[method][qid]["metrics"]["recall_at_5"] for qid in ids
            )
            for method in METHODS
        }

        category_metrics[category] = values

        print(f"\n{category} ({len(ids)} questions)")

        for method, value in values.items():
            print(f"  {method}: {value:.2%}")

    print("\n========== FILTERING IMPACT ==========")

    changes = {}

    for before, after in (
        ("hybrid", "filtered_hybrid"),
        ("hybrid_rerank", "filtered_hybrid_rerank"),
    ):
        improved = []
        regressed = []
        unchanged = []

        for q in answerable:
            qid = q["question_id"]
            old = runs[before][qid]["metrics"]["recall_at_5"]
            new = runs[after][qid]["metrics"]["recall_at_5"]

            if new > old:
                improved.append(qid)
            elif new < old:
                regressed.append(qid)
            else:
                unchanged.append(qid)

        changes[after] = {
            "improved": improved,
            "regressed": regressed,
            "unchanged": unchanged,
        }

        print(f"\n{before} -> {after}")
        print("Improved:", improved)
        print("Regressed:", regressed)
        print("Unchanged:", len(unchanged))

    print("\n========== GOLD EVIDENCE AVAILABILITY ==========")

    chunks_path = ROOT / "data/processed/corpus_v1/chunks.jsonl"

    needed_accessions = {
        location["accession"]
        for q in answerable
        for unit in q["gold_evidence"]
        for location in unit["locations"]
    }

    chunks = defaultdict(list)

    with chunks_path.open(encoding="utf-8") as stream:
        for line in stream:
            chunk = json.loads(line)

            if chunk["accession"] in needed_accessions:
                chunks[chunk["accession"]].append(chunk)

    total_units = 0
    available_units = 0
    unavailable = []
    excluded_by_scope = []
    availability = {}

    for q in answerable:
        qid = q["question_id"]
        scope = scopes[qid]
        availability[qid] = {}

        for unit in q["gold_evidence"]:
            total_units += 1
            matches = {}

            for location in unit["locations"]:
                for chunk in chunks[location["accession"]]:
                    if supports_location(chunk, location):
                        matches[chunk["chunk_id"]] = chunk

            eligible = [
                chunk
                for chunk in matches.values()
                if (not scope.tickers or chunk["ticker"] in scope.tickers)
                and (
                    not scope.fiscal_years or chunk["fiscal_year"] in scope.fiscal_years
                )
            ]

            unit_id = unit["unit_id"]

            availability[qid][unit_id] = {
                "matching_chunks": len(matches),
                "eligible_chunks": len(eligible),
            }

            if matches:
                available_units += 1

                if not eligible:
                    excluded_by_scope.append([qid, unit_id])
            else:
                unavailable.append([qid, unit_id])

    print("Gold evidence units:", total_units)
    print("Available under strict matching:", available_units)
    print("Unavailable under strict matching:", unavailable)
    print("Excluded by metadata scope:", excluded_by_scope)

    print("\n========== REMAINING FAILURES ==========")

    failures = []

    for q in answerable:
        qid = q["question_id"]
        row = runs["filtered_hybrid_rerank"][qid]
        metrics = row["metrics"]

        if metrics["recall_at_5"] == 1:
            continue

        scope = scopes[qid]

        item = {
            "question_id": qid,
            "question": q["question"],
            "category": q["category"],
            "tickers": list(scope.tickers),
            "fiscal_years": list(scope.fiscal_years),
            "recall_at_5": {
                method: runs[method][qid]["metrics"]["recall_at_5"]
                for method in METHODS
            },
            "recall_at_10": metrics["recall_at_10"],
            "matched_evidence_ranks": metrics["matched_evidence_ranks"],
            "evidence_availability": availability[qid],
        }

        failures.append(item)
        print(json.dumps(item, ensure_ascii=False, indent=2))

    report = {
        "scope_coverage": scope_summary,
        "category_recall_at_5": category_metrics,
        "filtering_impact": changes,
        "total_evidence_units": total_units,
        "available_evidence_units": available_units,
        "unavailable_evidence_units": unavailable,
        "excluded_by_scope": excluded_by_scope,
        "evidence_availability": availability,
        "remaining_failures": failures,
    }

    output = ROOT / "results/retrieval_failure_analysis_v1.json"
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\nSaved:", output)
    print("FAILURE ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
