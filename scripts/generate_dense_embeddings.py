import argparse
import hashlib
import json
import platform
import shutil
import time
import tomllib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

EXPECTED_HASHES = {
    "chunks.jsonl": (
        "89a746338117f8de07b2701becc0f97a2cdbb181af98a1a6dbe006f4d5bbf928"
    ),
    "chunks_v1.json": (
        "5d4299ec14bdd8cb53b76843c62921f3c1c0e4e2d0cc09858c97a57afe965f2b"
    ),
    "embedding.toml": (
        "12700d086dae22637a26ab073cb0964bada7668f5b7c0e6abf91e216d36bd746"
    ),
}

BATCH_SIZE = 32


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_inputs(
    input_dir: Path,
    corpus_version: str,
    manifest_sha256: str | None = None,
) -> tuple:
    manifest_name = f"chunks_{corpus_version}.json"
    manifest_path = input_dir / manifest_name

    if corpus_version == "v1":
        expected_hashes = EXPECTED_HASHES.copy()
    else:
        require(bool(manifest_sha256), "Manifest hash required for v2")

        require(
            sha256(manifest_path) == manifest_sha256,
            "Chunk manifest hash mismatch",
        )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        expected_hashes = {
            "chunks.jsonl": manifest["chunks_sha256"],
            manifest_name: manifest_sha256,
            "embedding.toml": EXPECTED_HASHES["embedding.toml"],
        }

    for filename, expected in expected_hashes.items():
        require(
            sha256(input_dir / filename) == expected,
            f"Input hash mismatch: {filename}",
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = tomllib.loads((input_dir / "embedding.toml").read_text(encoding="utf-8"))

    require(
        manifest["version"] == corpus_version,
        "Corpus version mismatch",
    )

    require(
        manifest["status"]
        in {
            "frozen",
            "rebuilt_pending_retrieval_evaluation",
        },
        "Unexpected corpus status",
    )

    require(config == manifest["embedding"], "Configuration mismatch")
    require(config["normalize_embeddings"] is True, "Normalization disabled")

    with (input_dir / "chunks.jsonl").open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]

    require(
        len(records) == manifest["final_chunks"] and len(records) > 0,
        "Unexpected chunk count",
    )

    ids = [record["chunk_id"] for record in records]
    require(len(ids) == len(set(ids)), "Duplicate chunk IDs")

    for record in records:
        require(bool(record["embedding_text"].strip()), "Empty text")
        require(
            0 < record["actual_tokens"] <= config["max_sequence_tokens"],
            f"Invalid token count: {record['chunk_id']}",
        )

    print(f"Corpus {corpus_version} input validation: PASS")
    return records, config, expected_hashes


def validate_tokenization(model, records: list, max_tokens: int) -> None:
    for start in range(0, len(records), 256):
        batch = records[start : start + 256]

        encoded = model.tokenizer(
            [record["embedding_text"] for record in batch],
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=False,
        )

        for record, ids in zip(batch, encoded["input_ids"], strict=True):
            require(
                len(ids) == record["actual_tokens"],
                f"Tokenizer mismatch: {record['chunk_id']}",
            )
            require(len(ids) <= max_tokens, "Token overflow")

    print("Full-corpus tokenizer validation: PASS")


def validate_vectors(vectors, count: int, dimension: int):
    require(
        vectors.shape == (count, dimension),
        f"Invalid vector shape: {vectors.shape}",
    )
    require(vectors.dtype == np.float32, "Invalid vector dtype")
    require(bool(np.isfinite(vectors).all()), "Non-finite vectors")

    norms = np.linalg.norm(vectors, axis=1)

    require(
        bool(np.allclose(norms, 1.0, atol=1e-5, rtol=0)),
        "Normalization failed",
    )

    return norms


def generate(
    input_dir: Path,
    output_dir: Path,
    corpus_version: str = "v1",
    manifest_sha256: str | None = None,
) -> None:
    require(
        platform.python_version() == "3.11.9",
        "Unexpected Python version",
    )
    require(torch.cuda.is_available(), "CUDA unavailable")
    require(not output_dir.exists(), "Output already exists")

    records, config, expected_hashes = load_inputs(
        input_dir, corpus_version, manifest_sha256
    )

    model = SentenceTransformer(
        config["model_id"],
        revision=config["revision"],
        device="cuda:0",
        trust_remote_code=False,
    )
    model.eval()

    dimension = config["embedding_dimension"]

    require(
        model.get_embedding_dimension() == dimension,
        "Embedding dimension mismatch",
    )
    require(
        model.max_seq_length == config["max_sequence_tokens"],
        "Sequence length mismatch",
    )
    require(
        all(p.dtype == torch.float32 for p in model.parameters()),
        "Model parameters are not FP32",
    )
    require(model.device.type == "cuda", "Model is not on CUDA")
    require(model.default_prompt_name is None, "Unexpected default prompt")

    validate_tokenization(model, records, config["max_sequence_tokens"])

    texts = [record["embedding_text"] for record in records]

    model.encode(
        texts[:BATCH_SIZE],
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        precision="float32",
        show_progress_bar=False,
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()

    vectors = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        precision="float32",
        show_progress_bar=True,
    )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak_memory = torch.cuda.max_memory_allocated(0) / 1024**2

    norms = validate_vectors(vectors, len(records), dimension)

    positions = sorted(
        {
            0,
            len(records) // 4,
            len(records) // 2,
            3 * len(records) // 4,
            len(records) - 1,
        }
    )

    reference = model.encode(
        [texts[index] for index in positions],
        batch_size=len(positions),
        normalize_embeddings=True,
        convert_to_numpy=True,
        precision="float32",
        show_progress_bar=False,
    )

    similarities = np.sum(vectors[positions] * reference, axis=1)

    require(
        bool(np.all(similarities >= 0.9999)),
        "Sampled vector alignment check failed",
    )

    print("Embedding matrix validation: PASS")
    print("Sampled vector alignment: PASS")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_dir.with_name(output_dir.name + ".tmp")
    temporary.mkdir(exist_ok=False)

    try:
        vectors_path = temporary / "dense_embeddings.npy"
        ids_path = temporary / "chunk_ids.jsonl"

        np.save(vectors_path, vectors, allow_pickle=False)

        with ids_path.open("w", encoding="utf-8", newline="\n") as file:
            for index, record in enumerate(records):
                file.write(
                    json.dumps(
                        {
                            "row": index,
                            "chunk_id": record["chunk_id"],
                        }
                    )
                    + "\n"
                )

        saved = np.load(vectors_path, allow_pickle=False)

        require(
            bool(np.array_equal(saved, vectors)),
            "Saved vectors differ from generated vectors",
        )

        with ids_path.open(encoding="utf-8") as file:
            mappings = [json.loads(line) for line in file]

        require(len(mappings) == len(records), "Mapping count mismatch")

        for index, (mapping, record) in enumerate(zip(mappings, records, strict=True)):
            require(
                mapping
                == {
                    "row": index,
                    "chunk_id": record["chunk_id"],
                },
                "Saved mapping mismatch",
            )

        lock_path = (
            Path(__file__).resolve().parents[1]
            / "environments"
            / "embedding"
            / "uv.lock"
        )

        manifest = {
            "version": corpus_version,
            "status": "validated",
            "input_hashes": expected_hashes,
            "script_sha256": sha256(Path(__file__)),
            "environment_lock_sha256": sha256(lock_path),
            "embedding": config,
            "vector_count": len(records),
            "dimension": dimension,
            "dtype": str(vectors.dtype),
            "batch_size": BATCH_SIZE,
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "gpu": torch.cuda.get_device_name(0),
                "cuda": torch.version.cuda,
                "dependencies": {
                    name: version(name)
                    for name in [
                        "torch",
                        "transformers",
                        "sentence-transformers",
                        "huggingface-hub",
                        "tokenizers",
                        "numpy",
                        "safetensors",
                    ]
                },
            },
            "artifacts": {
                path.name: {
                    "sha256": sha256(path),
                    "size_bytes": path.stat().st_size,
                }
                for path in [vectors_path, ids_path]
            },
            "validation": {
                "tokenizer_mismatches": 0,
                "oversized_inputs": 0,
                "duplicate_chunk_ids": 0,
                "finite_vectors": True,
                "normalized_vectors": True,
                "minimum_norm": float(norms.min()),
                "maximum_norm": float(norms.max()),
                "alignment_samples": len(positions),
                "minimum_alignment_similarity": float(similarities.min()),
                "saved_artifacts_verified": True,
            },
            "performance": {
                "encoding_seconds": round(elapsed, 3),
                "chunks_per_second": round(len(records) / elapsed, 3),
                "peak_gpu_allocated_mib": round(peak_memory, 3),
            },
        }

        (temporary / "embedding_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

        temporary.rename(output_dir)

    except Exception:
        shutil.rmtree(temporary)
        raise

    print(json.dumps(manifest, indent=2))
    print("Output directory:", output_dir)
    print("DENSE EMBEDDING GENERATION PASSED")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--corpus-version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args()

    print("========== START: DENSE EMBEDDING GENERATION ==========")

    try:
        generate(
            args.input_dir,
            args.output_dir,
            args.corpus_version,
            args.manifest_sha256,
        )
    finally:
        print("========== END: DENSE EMBEDDING GENERATION ==========")


if __name__ == "__main__":
    main()
