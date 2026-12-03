import argparse
import hashlib
import json
import time
from getpass import getpass
from pathlib import Path
from urllib.parse import urlparse
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/processed/corpus_v1"
EMBEDDINGS = CORPUS / "dense_embeddings_v1"

COLLECTION = "sec_filings_v1"
COUNT = 28185
DIMENSION = 384
BATCH_SIZE = 64

EXPECTED_HASHES = {
    CORPUS / "chunks.jsonl": (
        "89a746338117f8de07b2701becc0f97a2cdbb181af98a1a6dbe006f4d5bbf928"
    ),
    EMBEDDINGS / "dense_embeddings.npy": (
        "ce013ad419e18f7d1c45b00c69a9c585712e6e21a6fefa97b7d5532f04bd9067"
    ),
    EMBEDDINGS / "chunk_ids.jsonl": (
        "2a585aa78a144d61e4f8a7de41d1dc71e0e459755412d1fc709e64934e530cc9"
    ),
    EMBEDDINGS / "embedding_manifest.json": (
        "75e5e74aeb614a3d05a7137cfadcaceb38740ad78e72f6b21a5c601f4cd52f05"
    ),
}

INDEXES = {
    "ticker": models.PayloadSchemaType.KEYWORD,
    "fiscal_year": models.PayloadSchemaType.INTEGER,
    "accession": models.PayloadSchemaType.KEYWORD,
}

METADATA = {
    "corpus_version": "v1",
    "embedding_model": "BAAI/bge-small-en-v1.5",
    "embedding_revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "chunks_sha256": EXPECTED_HASHES[CORPUS / "chunks.jsonl"],
    "vectors_sha256": EXPECTED_HASHES[EMBEDDINGS / "dense_embeddings.npy"],
}


def configure_version(corpus_version):
    global CORPUS, EMBEDDINGS, COLLECTION, COUNT
    global EXPECTED_HASHES, METADATA

    if corpus_version == "v1":
        return

    require(corpus_version == "v2", "Unsupported corpus version")

    CORPUS = ROOT / "data/processed/corpus_v2"
    EMBEDDINGS = CORPUS / "dense_embeddings_v2"
    COLLECTION = "sec_filings_v2"

    chunk_manifest_path = ROOT / "data/manifests/chunks_v2.json"
    embedding_manifest_path = EMBEDDINGS / "embedding_manifest.json"

    require(
        sha256(chunk_manifest_path)
        == "5d54df509370d11e966ff2c8f75c345082899e4f798ed5845c2a591203f9e9a1",
        "Chunk manifest hash mismatch",
    )

    require(
        sha256(embedding_manifest_path)
        == "06a6cd0504ffe0effa8ed2c1e6f75b9379f97152bc9f12e40df1690b928a59cc",
        "Embedding manifest hash mismatch",
    )

    chunks = json.loads(chunk_manifest_path.read_text(encoding="utf-8"))

    embeddings = json.loads(embedding_manifest_path.read_text(encoding="utf-8"))

    require(chunks["version"] == "v2", "Chunk version mismatch")
    require(embeddings["version"] == "v2", "Embedding version mismatch")
    require(embeddings["status"] == "validated", "Unvalidated embeddings")

    COUNT = chunks["final_chunks"]

    require(
        COUNT == embeddings["vector_count"],
        "Manifest count mismatch",
    )

    require(
        embeddings["dimension"] == DIMENSION,
        "Dimension mismatch",
    )

    require(
        embeddings["input_hashes"]["chunks.jsonl"] == chunks["chunks_sha256"],
        "Embedding corpus mismatch",
    )

    require(
        embeddings["input_hashes"]["chunks_v2.json"] == sha256(chunk_manifest_path),
        "Embedding chunk manifest mismatch",
    )

    require(
        embeddings["embedding"] == chunks["embedding"],
        "Embedding configuration mismatch",
    )

    EXPECTED_HASHES = {
        CORPUS / "chunks.jsonl": chunks["chunks_sha256"],
        embedding_manifest_path: sha256(embedding_manifest_path),
    }

    for name in ("dense_embeddings.npy", "chunk_ids.jsonl"):
        EXPECTED_HASHES[EMBEDDINGS / name] = embeddings["artifacts"][name]["sha256"]

    METADATA = {
        "corpus_version": corpus_version,
        "embedding_model": embeddings["embedding"]["model_id"],
        "embedding_revision": embeddings["embedding"]["revision"],
        "chunks_sha256": chunks["chunks_sha256"],
        "vectors_sha256": EXPECTED_HASHES[EMBEDDINGS / "dense_embeddings.npy"],
    }


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def point_id(chunk_id):
    return str(
        uuid5(
            NAMESPACE_URL,
            f"sec-filing-intelligence/{CORPUS.name}/{chunk_id}",
        )
    )


def records():
    with (
        (CORPUS / "chunks.jsonl").open(encoding="utf-8") as chunks,
        (EMBEDDINGS / "chunk_ids.jsonl").open(encoding="utf-8") as mappings,
    ):
        for row, (chunk_line, mapping_line) in enumerate(
            zip(chunks, mappings, strict=True)
        ):
            chunk = json.loads(chunk_line)
            mapping = json.loads(mapping_line)

            require(
                mapping["row"] == row and mapping["chunk_id"] == chunk["chunk_id"],
                f"Mapping mismatch at row {row}",
            )

            yield row, chunk


def validate_inputs():
    for path, expected in EXPECTED_HASHES.items():
        require(path.is_file(), f"Missing artifact: {path}")
        require(sha256(path) == expected, f"Hash mismatch: {path}")
        print(f"{path.name}: PASS")

    vectors = np.load(
        EMBEDDINGS / "dense_embeddings.npy",
        mmap_mode="r",
        allow_pickle=False,
    )

    require(vectors.shape == (COUNT, DIMENSION), "Invalid vector shape")
    require(vectors.dtype == np.float32, "Invalid vector dtype")

    ids = set()

    for row, chunk in records():
        require(row < COUNT, "Unexpected additional chunk")

        identifier = point_id(chunk["chunk_id"])
        require(identifier not in ids, "Duplicate point ID")
        ids.add(identifier)

        vector = vectors[row]
        require(np.isfinite(vector).all(), f"Invalid vector at row {row}")
        require(
            np.isclose(np.linalg.norm(vector), 1.0, atol=1e-5, rtol=0),
            f"Invalid vector norm at row {row}",
        )

    require(len(ids) == COUNT, "Unexpected chunk count")

    print(f"Validated {COUNT:,} chunk-vector pairs")
    return vectors


def connect():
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
        "Invalid Qdrant Cloud endpoint",
    )

    key = getpass("Enter Qdrant database API key: ").strip()
    require(bool(key), "API key is empty")

    return QdrantClient(
        url=url,
        api_key=key,
        timeout=60,
        prefer_grpc=False,
    )


def prepare_collection(client):
    if not client.collection_exists(COLLECTION):
        require(
            client.create_collection(
                collection_name=COLLECTION,
                vectors_config={
                    "dense": models.VectorParams(
                        size=DIMENSION,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={"sparse": models.SparseVectorParams()},
                on_disk_payload=True,
                metadata=METADATA,
            ),
            "Collection creation failed",
        )

        print("Collection created")
    else:
        print("Existing collection found; validating configuration")

    info = client.get_collection(COLLECTION)
    params = info.config.params
    dense = params.vectors

    require(isinstance(dense, dict), "Expected named vectors")
    require(set(dense) == {"dense"}, "Unexpected dense vector names")
    require(dense["dense"].size == DIMENSION, "Dimension mismatch")
    require(
        dense["dense"].distance == models.Distance.COSINE,
        "Distance mismatch",
    )
    require(
        "sparse" in (params.sparse_vectors or {}),
        "Sparse configuration missing",
    )
    require(params.on_disk_payload is True, "Payload storage mismatch")
    require(
        info.config.quantization_config is None,
        "Unexpected quantization",
    )
    require(
        getattr(info.config, "metadata", None) == METADATA,
        "Collection metadata mismatch; refusing upload",
    )

    for field, schema in INDEXES.items():
        existing = info.payload_schema.get(field)

        if existing is None:
            client.create_payload_index(
                collection_name=COLLECTION,
                field_name=field,
                field_schema=schema,
                wait=True,
            )
        else:
            require(
                existing.data_type == schema,
                f"Payload index mismatch: {field}",
            )

    print("Collection configuration and payload indexes: PASS")


def upload(client, vectors):
    batch = []
    uploaded = 0
    started = time.perf_counter()

    for row, chunk in records():
        batch.append(
            models.PointStruct(
                id=point_id(chunk["chunk_id"]),
                vector={"dense": vectors[row].tolist()},
                payload=chunk,
            )
        )

        if len(batch) == BATCH_SIZE or row == COUNT - 1:
            client.upload_points(
                collection_name=COLLECTION,
                points=batch,
                batch_size=BATCH_SIZE,
                parallel=1,
                max_retries=3,
                wait=True,
            )

            uploaded += len(batch)
            batch.clear()

            if uploaded % 1024 == 0 or uploaded == COUNT:
                print(f"Uploaded {uploaded:,}/{COUNT:,}", flush=True)

    require(uploaded == COUNT, "Upload count mismatch")

    print(f"Upload time: {time.perf_counter() - started:.2f} seconds")


def payload_hash(payload):
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def verify_index(client, vectors):
    count = client.count(
        collection_name=COLLECTION,
        exact=True,
    ).count

    require(count == COUNT, f"Unexpected remote count: {count}")
    print(f"Exact remote point count: {count:,} PASS")

    expected = {}
    sample_rows = {0, COUNT // 4, COUNT // 2, 3 * COUNT // 4, COUNT - 1}
    samples = {}

    for row, chunk in records():
        identifier = point_id(chunk["chunk_id"])
        expected[identifier] = payload_hash(chunk)

        if row in sample_rows:
            samples[identifier] = row

    offset = None
    verified = 0

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=128,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            identifier = str(point.id)

            require(identifier in expected, "Unexpected remote point")
            require(
                payload_hash(point.payload) == expected.pop(identifier),
                f"Payload mismatch: {identifier}",
            )

            verified += 1

        if offset is None:
            break

    require(not expected and verified == COUNT, "Incomplete index")

    print(f"All {verified:,} point IDs and payloads: PASS")

    retrieved = client.retrieve(
        collection_name=COLLECTION,
        ids=list(samples),
        with_payload=False,
        with_vectors=["dense"],
    )

    require(len(retrieved) == len(samples), "Missing vector samples")

    for point in retrieved:
        row = samples[str(point.id)]
        remote = np.asarray(point.vector["dense"], dtype=np.float32)
        local = vectors[row]

        require(remote.shape == (DIMENSION,), "Remote dimension mismatch")
        require(np.isfinite(remote).all(), "Non-finite remote vector")
        require(
            np.allclose(remote, local, atol=1e-6, rtol=1e-5),
            f"Remote vector mismatch at row {row}",
        )

    print("Stored vector alignment samples: PASS")

    result = client.query_points(
        collection_name=COLLECTION,
        query=vectors[0].tolist(),
        using="dense",
        search_params=models.SearchParams(exact=True),
        limit=5,
        with_payload=["chunk_id", "ticker", "fiscal_year"],
    )

    require(bool(result.points), "Search returned no results")
    require(
        result.points[0].score >= 0.9999,
        "Self-similarity search failed",
    )

    print("Dense search smoke test: PASS")

    info = client.get_collection(COLLECTION)

    print("\nCollection status:", info.status)
    print("Optimizer status:", info.optimizer_status)
    print("Indexed vectors:", info.indexed_vectors_count)
    print("Payload indexes:", list(info.payload_schema))
    print("\nQDRANT INDEXING AND DATA VERIFICATION PASSED")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-version", choices=["v1", "v2"], default="v1")
    args = parser.parse_args()

    configure_version(args.corpus_version)
    print("Target collection:", COLLECTION)
    vectors = validate_inputs()
    client = connect()

    try:
        print("Server:", client.info())
        prepare_collection(client)

        info = client.get_collection(COLLECTION)

        require(
            "bm25" not in (info.config.params.sparse_vectors or {}),
            "BM25 already configured; refusing dense re-upload",
        )

        upload(client, vectors)
        verify_index(client, vectors)
    finally:
        client.close()


if __name__ == "__main__":
    main()
