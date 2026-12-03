import argparse
import hashlib
import json
import time

import index_dense_vectors as dense
from fastembed import SparseTextEmbedding
from qdrant_client import models

BATCH_SIZE = 128
VECTOR_NAME = "bm25"


def batches(missing_ids):
    batch = []

    with (dense.CORPUS / "chunks.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)

            if dense.point_id(row["chunk_id"]) not in missing_ids:
                continue

            batch.append(row)

            if len(batch) == BATCH_SIZE:
                yield batch
                batch = []

    if batch:
        yield batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-version", choices=["v1", "v2"], default="v1")
    args = parser.parse_args()

    dense.configure_version(args.corpus_version)

    collection = dense.COLLECTION
    count = dense.COUNT
    chunks = dense.CORPUS / "chunks.jsonl"

    with chunks.open("rb") as handle:
        actual_hash = hashlib.file_digest(handle, "sha256").hexdigest()

    if actual_hash != dense.EXPECTED_HASHES[chunks]:
        raise RuntimeError("Chunk corpus hash mismatch")

    print("Target collection:", collection)
    client = dense.connect()

    try:
        if client.count(collection, exact=True).count != count:
            raise RuntimeError("Collection count mismatch")

        info = client.get_collection(collection)
        if info.config.metadata != dense.METADATA:
            raise RuntimeError("Collection metadata mismatch")

        sparse_config = info.config.params.sparse_vectors or {}

        if VECTOR_NAME not in sparse_config:
            client.create_vector_name(
                collection_name=collection,
                vector_name=VECTOR_NAME,
                vector_name_config=models.SparseVectorNameConfig(
                    sparse=models.SparseVectorConfig(
                        modifier=models.Modifier.IDF,
                    ),
                ),
            )

        info = client.get_collection(collection)

        if (
            info.config.params.sparse_vectors[VECTOR_NAME].modifier
            != models.Modifier.IDF
        ):
            raise RuntimeError("BM25 IDF configuration mismatch")

        missing_filter = models.Filter(
            must_not=[models.HasVectorCondition(has_vector=VECTOR_NAME)]
        )

        missing_ids = set()
        offset = None

        while True:
            points, offset = client.scroll(
                collection_name=collection,
                scroll_filter=missing_filter,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )

            missing_ids.update(str(point.id) for point in points)

            if offset is None:
                break

        existing_count = count - len(missing_ids)

        print("Existing BM25 vectors:", existing_count)
        print("Missing BM25 vectors:", len(missing_ids))

        model = SparseTextEmbedding(
            model_name="Qdrant/bm25",
            threads=2,
        )

        started = time.perf_counter()
        uploaded = existing_count

        for batch in batches(missing_ids):
            vectors = model.embed(
                [row["embedding_text"] for row in batch],
                batch_size=BATCH_SIZE,
            )

            updates = []

            for row, vector in zip(batch, vectors, strict=True):
                if len(vector.indices) == 0:
                    raise RuntimeError(f"Empty vector: {row['chunk_id']}")

                updates.append(
                    models.PointVectors(
                        id=dense.point_id(row["chunk_id"]),
                        vector={
                            VECTOR_NAME: models.SparseVector(
                                indices=vector.indices.tolist(),
                                values=vector.values.tolist(),
                            )
                        },
                    )
                )

            client.update_vectors(
                collection_name=collection,
                points=updates,
                wait=True,
            )

            uploaded += len(updates)

            print(
                f"Uploaded {uploaded:,}/{count:,} ({uploaded / count:.1%})",
                flush=True,
            )

        if uploaded != count:
            raise RuntimeError("Upload count mismatch")

        sparse_count = client.count(
            collection_name=collection,
            count_filter=models.Filter(
                must=[models.HasVectorCondition(has_vector=VECTOR_NAME)]
            ),
            exact=True,
        ).count

        dense_count = client.count(
            collection_name=collection,
            count_filter=models.Filter(
                must=[models.HasVectorCondition(has_vector="dense")]
            ),
            exact=True,
        ).count

        if sparse_count != count or dense_count != count:
            raise RuntimeError("Vector coverage mismatch")

        elapsed = time.perf_counter() - started

        print("\n========== INDEXING RESULTS ==========")
        print("Dense vectors:", dense_count)
        print("Sparse vectors:", sparse_count)
        print("Sparse model: Qdrant/bm25")
        print("IDF modifier: enabled")
        print(f"Elapsed seconds: {elapsed:.2f}")
        print("BM25 INDEXING PASSED")

    finally:
        client.close()


if __name__ == "__main__":
    main()
