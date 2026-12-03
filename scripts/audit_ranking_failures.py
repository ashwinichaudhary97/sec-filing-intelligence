import json
from itertools import combinations
from pathlib import Path

import numpy as np

from sec_filing_intelligence.evaluation import supports_location

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "data/processed/evaluation"
EMBEDDINGS = ROOT / "data/processed/corpus_v2/dense_embeddings_v2"


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def supports_unit(result, unit):
    return any(
        supports_location(result["payload"], location) for location in unit["locations"]
    )


def first_rank(results, unit):
    return next(
        (rank for rank, result in enumerate(results, 1) if supports_unit(result, unit)),
        None,
    )


def main():
    questions = {
        row["question_id"]: row
        for row in read_jsonl(ROOT / "data/benchmark/dev.jsonl")
        if row["answerable"]
    }

    candidates = {
        row["question_id"]: row["results"]
        for row in read_jsonl(EVALUATION / "candidate_pool_v2.jsonl")
    }

    reranked = {
        row["question_id"]: row
        for row in read_jsonl(
            EVALUATION / "offline_reranking_v2" / "temporal_hybrid_rerank_50_v2.jsonl"
        )
    }

    vectors = np.load(
        EMBEDDINGS / "dense_embeddings.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    mapping = read_jsonl(EMBEDDINGS / "chunk_ids.jsonl")
    indices = {row["chunk_id"]: index for index, row in enumerate(mapping)}

    assert vectors.shape == (28211, 384)
    assert len(indices) == 28211
    assert set(questions) == set(candidates) == set(reranked)
    assert len(questions) == 34

    audit = []
    missing_units = 0
    ranking_misses = 0
    candidate_misses = 0

    for question_id, question in questions.items():
        row = reranked[question_id]

        if row["metrics"]["recall_at_5"] == 1.0:
            continue

        pool = candidates[question_id]
        ranked = row["results"]
        top = ranked[:5]

        assert len(pool) == 50
        assert len(top) == 5

        print(f"\n{question_id}: {question['question']}")

        pairs = []

        for (i, left), (j, right) in combinations(enumerate(top, 1), 2):
            a = left["payload"]
            b = right["payload"]

            same_filing = a["accession"] == b["accession"]

            shared = (
                set(a["source_element_ids"]) & set(b["source_element_ids"])
                if same_filing
                else set()
            )

            similarity = float(
                vectors[indices[a["chunk_id"]]] @ vectors[indices[b["chunk_id"]]]
            )

            pairs.append(
                {
                    "ranks": [i, j],
                    "same_filing": same_filing,
                    "shared_source_elements": len(shared),
                    "cosine_similarity": similarity,
                }
            )

        missing = []

        for unit in question["gold_evidence"]:
            rerank_rank = first_rank(ranked, unit)

            if rerank_rank is not None and rerank_rank <= 5:
                continue

            candidate_rank = first_rank(pool, unit)
            missing_units += 1

            if candidate_rank is None:
                cause = "strict_evidence_not_in_pool"
                candidate_misses += 1
            else:
                cause = "ranking_miss"
                ranking_misses += 1

            missing.append(
                {
                    "unit_id": unit["unit_id"],
                    "candidate_rank": candidate_rank,
                    "reranked_rank_at_10": rerank_rank,
                    "classification": cause,
                }
            )

            print(
                f"  {unit['unit_id']}: "
                f"candidate={candidate_rank}, "
                f"reranked={rerank_rank}, "
                f"{cause}"
            )

        overlap_pairs = sum(pair["shared_source_elements"] > 0 for pair in pairs)

        print(f"  Shared-source pairs: {overlap_pairs}/10")
        print(
            "  Maximum pair similarity: "
            f"{max(p['cosine_similarity'] for p in pairs):.4f}"
        )

        audit.append(
            {
                "question_id": question_id,
                "question": question["question"],
                "missing_units": missing,
                "top_five": [
                    {
                        "rank": rank,
                        "chunk_id": result["payload"]["chunk_id"],
                        "ticker": result["payload"]["ticker"],
                        "fiscal_year": result["payload"]["fiscal_year"],
                        "content": result["payload"]["content"],
                    }
                    for rank, result in enumerate(top, 1)
                ],
                "pairwise_overlap": pairs,
            }
        )

    assert len(audit) == 8
    assert missing_units == 11

    summary = {
        "incomplete_questions": len(audit),
        "missing_evidence_units": missing_units,
        "ranking_misses": ranking_misses,
        "strict_evidence_not_in_pool": candidate_misses,
        "questions_with_shared_source_pairs": sum(
            any(pair["shared_source_elements"] > 0 for pair in row["pairwise_overlap"])
            for row in audit
        ),
    }

    output = EVALUATION / "ranking_failure_audit_v2.json"

    output.write_text(
        json.dumps(
            {"summary": summary, "questions": audit},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n========== AUDIT SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {output}")
    print("RANKING FAILURE AUDIT PASSED")


if __name__ == "__main__":
    main()
