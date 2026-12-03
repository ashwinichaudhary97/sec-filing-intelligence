import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sec_filing_intelligence.benchmark import load_benchmark  # noqa: E402
from sec_filing_intelligence.evaluation import evaluate_question  # noqa: E402

MODEL_ID = "BAAI/bge-reranker-base"
REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
DEPTHS = (20, 50)
BATCH_SIZE = 16

EXPECTED_HASH = "a12f39bbf3a67d63e2c1ab85f3a846df89ef7775c37add1d23fd067be9c94a5c"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--corpus-version", choices=["v1", "v2"], default="v1")
    args = parser.parse_args()
    corpus_version = args.corpus_version

    benchmark = args.input_dir / "dev.jsonl"
    candidates = args.input_dir / f"candidate_pool_{corpus_version}.jsonl"
    manifest = json.loads(
        (args.input_dir / "input_manifest.json").read_text(encoding="utf-8")
    )

    if manifest.get("corpus_version", "v1") != corpus_version:
        raise RuntimeError("Candidate corpus version mismatch")

    if sha256(benchmark) != EXPECTED_HASH:
        raise RuntimeError("Benchmark hash mismatch")

    if sha256(candidates) != manifest["candidates_sha256"]:
        raise RuntimeError("Candidate file hash mismatch")

    questions = [q for q in load_benchmark(benchmark, "dev") if q["answerable"]]

    with candidates.open(encoding="utf-8") as handle:
        pools = [json.loads(line) for line in handle if line.strip()]

    if len(questions) != 34 or len(pools) != 34:
        raise RuntimeError("Unexpected question count")

    if [q["question_id"] for q in questions] != [p["question_id"] for p in pools]:
        raise RuntimeError("Candidate alignment mismatch")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Model:", MODEL_ID)
    print("Revision:", REVISION)

    model = CrossEncoder(
        MODEL_ID,
        revision=REVISION,
        device="cuda",
        max_length=512,
        trust_remote_code=False,
    )
    model.eval()

    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("Unexpected model precision")

    model.rank(
        "Financial filing retrieval warmup",
        ["Annual financial statements."],
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    outputs = {depth: [] for depth in DEPTHS}

    for index, (question, pool) in enumerate(
        zip(questions, pools, strict=True), start=1
    ):
        results = pool["results"]

        if not 1 <= len(results) <= 50:
            raise RuntimeError("Invalid candidate count")

        if [r["rank"] for r in results] != list(range(1, len(results) + 1)):
            raise RuntimeError("Invalid candidate ranks")

        if len({r["point_id"] for r in results}) != len(results):
            raise RuntimeError("Duplicate candidates")

        passages = [r["payload"]["embedding_text"] for r in results]

        torch.cuda.synchronize()
        started = time.perf_counter()

        ranked = model.rank(
            question["question"],
            passages,
            top_k=len(passages),
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )

        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000

        ids = [int(item["corpus_id"]) for item in ranked]

        if sorted(ids) != list(range(len(results))):
            raise RuntimeError("Reranker candidate alignment mismatch")

        if not all(np.isfinite(float(item["score"])) for item in ranked):
            raise RuntimeError("Nonfinite reranker score")

        for depth in DEPTHS:
            selected = [item for item in ranked if int(item["corpus_id"]) < depth][:10]

            reranked = []

            for rank, item in enumerate(selected, start=1):
                candidate = results[int(item["corpus_id"])]

                reranked.append(
                    {
                        **candidate,
                        "hybrid_rank": candidate["rank"],
                        "hybrid_score": candidate["score"],
                        "rank": rank,
                        "score": float(item["score"]),
                    }
                )

            metrics = evaluate_question(question, reranked)

            outputs[depth].append(
                {
                    "question_id": question["question_id"],
                    "category": question["category"],
                    "candidate_depth": depth,
                    "metrics": metrics,
                    "results": reranked,
                    "shared_scoring_ms": elapsed_ms,
                }
            )

        r20 = outputs[20][-1]["metrics"]["recall_at_5"]
        r50 = outputs[50][-1]["metrics"]["recall_at_5"]

        print(
            f"{index:02d}/34 | {question['question_id']} | "
            f"R20@5: {r20:.1%} | R50@5: {r50:.1%} | "
            f"{elapsed_ms:.2f} ms",
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for depth, rows in outputs.items():
        summary = {
            "method": "temporal_hybrid_rerank",
            "corpus_version": corpus_version,
            "candidate_depth": depth,
            "prefetch_limit": 50,
            "evaluation_version": "v2",
            "evidence_matching": "strict_markdown_normalized_passage",
            "benchmark_sha256": EXPECTED_HASH,
            "candidates_sha256": manifest["candidates_sha256"],
            "answerable_questions": len(rows),
            "reranker": {
                "model_id": MODEL_ID,
                "revision": REVISION,
                "device": "cuda",
                "gpu": torch.cuda.get_device_name(0),
                "precision": "float32",
                "batch_size": BATCH_SIZE,
                "max_sequence_length": 512,
            },
            "metrics": {
                metric: statistics.mean(row["metrics"][metric] for row in rows)
                for metric in (
                    "recall_at_5",
                    "recall_at_10",
                    "mrr_at_10",
                    "complete_evidence_at_5",
                )
            },
            "mean_shared_scoring_ms": statistics.mean(
                row["shared_scoring_ms"] for row in rows
            ),
            "peak_gpu_memory_mib": (torch.cuda.max_memory_allocated() / 1024**2),
            "latency_note": (
                "Both depths reused the same scoring pass over "
                "the full candidate pool. Depth-specific latency "
                "was not measured."
            ),
        }

        name = f"temporal_hybrid_rerank_{depth}_{corpus_version}"

        (args.output_dir / f"{name}.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )

        with (args.output_dir / f"{name}.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        print("\n" + json.dumps(summary, indent=2))

    print("\nOFFLINE RERANKING COMPLETED")


if __name__ == "__main__":
    main()
