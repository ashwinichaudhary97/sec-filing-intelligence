import json
from importlib.metadata import version

import numpy as np
from index_dense_vectors import (
    COLLECTION,
    COUNT,
    DIMENSION,
    EMBEDDINGS,
    INDEXES,
    METADATA,
    ROOT,
    connect,
    point_id,
    records,
    require,
    sha256,
    validate_inputs,
)
from qdrant_client import models


def main():
    vectors = validate_inputs()
    client = connect()

    try:
        server = client.info()
        info = client.get_collection(COLLECTION)
        params = info.config.params

        require(
            client.count(COLLECTION, exact=True).count == COUNT,
            "Remote point count mismatch",
        )

        require(
            info.status == models.CollectionStatus.GREEN,
            f"Collection status: {info.status}",
        )

        require(
            isinstance(params.vectors, dict) and set(params.vectors) == {"dense"},
            "Dense configuration mismatch",
        )

        dense = params.vectors["dense"]

        require(dense.size == DIMENSION, "Dimension mismatch")
        require(
            dense.distance == models.Distance.COSINE,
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
            info.config.metadata == METADATA,
            "Collection metadata mismatch",
        )

        for field, schema in INDEXES.items():
            require(
                field in info.payload_schema
                and info.payload_schema[field].data_type == schema,
                f"Payload index mismatch: {field}",
            )

        print("Fresh connection and collection persistence: PASS")

        sample_rows = {
            0,
            COUNT // 4,
            COUNT // 2,
            3 * COUNT // 4,
            COUNT - 1,
        }

        samples = [(row, chunk) for row, chunk in records() if row in sample_rows]

        require(len(samples) == 5, "Missing local samples")

        search_results = []

        for row, chunk in samples:
            identifier = point_id(chunk["chunk_id"])

            stored = client.retrieve(
                collection_name=COLLECTION,
                ids=[identifier],
                with_payload=True,
                with_vectors=["dense"],
            )

            require(len(stored) == 1, "Missing stored point")
            require(
                stored[0].payload == chunk,
                "Stored payload mismatch",
            )

            remote = np.asarray(
                stored[0].vector["dense"],
                dtype=np.float32,
            )

            require(
                np.allclose(
                    remote,
                    vectors[row],
                    atol=1e-6,
                    rtol=1e-5,
                ),
                "Stored vector mismatch",
            )

            result = client.query_points(
                collection_name=COLLECTION,
                query=vectors[row].tolist(),
                using="dense",
                limit=5,
                with_payload=["chunk_id", "ticker", "fiscal_year"],
            ).points

            require(len(result) == 5, "Incomplete search results")
            require(
                all(np.isfinite(p.score) for p in result),
                "Invalid search scores",
            )

            exact = client.query_points(
                collection_name=COLLECTION,
                query=vectors[row].tolist(),
                using="dense",
                search_params=models.SearchParams(exact=True),
                limit=5,
                with_payload=False,
            ).points

            require(len(exact) == 5, "Incomplete exact results")
            require(
                exact[0].score >= 0.9999,
                "Exact self-similarity check failed",
            )

            overlap = len({str(p.id) for p in result} & {str(p.id) for p in exact})

            search_results.append(
                {
                    "row": row,
                    "top_score": result[0].score,
                    "exact_top_score": exact[0].score,
                    "top5_overlap": overlap,
                    "self_in_top5": any(str(p.id) == identifier for p in result),
                }
            )

            print(
                f"Search row {row}: "
                f"score={result[0].score:.6f}, "
                f"exact overlap={overlap}/5"
            )

        print("Stored sample vectors and payloads: PASS")
        print("Normal dense search: PASS")

        row, chunk = samples[0]

        filtered = client.query_points(
            collection_name=COLLECTION,
            query=vectors[row].tolist(),
            using="dense",
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="ticker",
                        match=models.MatchValue(value=chunk["ticker"]),
                    ),
                    models.FieldCondition(
                        key="fiscal_year",
                        match=models.MatchValue(value=chunk["fiscal_year"]),
                    ),
                ]
            ),
            limit=5,
            with_payload=["ticker", "fiscal_year"],
        ).points

        require(bool(filtered), "Filtered search returned no points")

        for point in filtered:
            require(
                point.payload["ticker"] == chunk["ticker"]
                and point.payload["fiscal_year"] == chunk["fiscal_year"],
                "Metadata filter mismatch",
            )

        print("Metadata filtering: PASS")

        info = client.get_collection(COLLECTION)

        manifest_dir = ROOT / "data/manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)

        embedding_source = EMBEDDINGS / "embedding_manifest.json"
        embedding_target = manifest_dir / "embeddings_v1.json"

        embedding_target.write_bytes(embedding_source.read_bytes())

        require(
            sha256(embedding_source) == sha256(embedding_target),
            "Embedding manifest preservation failed",
        )

        manifest = {
            "version": "v1",
            "status": "validated",
            "collection": COLLECTION,
            "corpus_version": "v1",
            "point_count": COUNT,
            "dense_vector": {
                "name": "dense",
                "dimension": DIMENSION,
                "distance": "cosine",
                "quantization": None,
            },
            "reserved_sparse_vector": "sparse",
            "payload_storage": "on_disk",
            "payload_schema": "complete_chunk_record",
            "payload_indexes": {
                field: schema.value for field, schema in INDEXES.items()
            },
            "point_id_scheme": "deterministic_uuid5",
            "collection_metadata": METADATA,
            "embedding_manifest": "data/manifests/embeddings_v1.json",
            "embedding_manifest_sha256": sha256(embedding_target),
            "indexing_script": "scripts/index_dense_vectors.py",
            "indexing_script_sha256": sha256(ROOT / "scripts/index_dense_vectors.py"),
            "qdrant_client_version": version("qdrant-client"),
            "qdrant_server_version": server.version,
            "collection_status": info.status.value,
            "indexed_vectors_count": info.indexed_vectors_count,
            "validation": {
                "exact_point_count": True,
                "fresh_connection": True,
                "collection_configuration": True,
                "sample_vectors_verified": len(samples),
                "sample_payloads_verified": len(samples),
                "normal_dense_search": True,
                "metadata_filtering": True,
                "search_diagnostics": search_results,
                "previous_upload_verification": {
                    "all_point_ids_verified": COUNT,
                    "all_payloads_verified": COUNT,
                    "reported_by": "project_author",
                },
            },
        }

        target = manifest_dir / "index_v1.json"

        target.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        print("\nSaved:", embedding_target.relative_to(ROOT))
        print("SHA256:", sha256(embedding_target))
        print("Saved:", target.relative_to(ROOT))
        print("SHA256:", sha256(target))
        print("Collection status:", info.status)
        print("Indexed vectors:", info.indexed_vectors_count)
        print("\nPHASE 4 FINAL VERIFICATION PASSED")

    finally:
        client.close()


if __name__ == "__main__":
    main()
