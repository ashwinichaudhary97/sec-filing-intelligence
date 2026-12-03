"""Deterministic retrospective development evidence evaluation."""

import hashlib
import json
import re
import statistics
import unicodedata
from pathlib import Path


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r" *\| *", "|", " ".join(text.split()))


def row(line):
    return tuple(normalize(c) for c in line.strip()[1:-1].split("|"))


def is_row(line):
    return line.strip().startswith("|") and line.strip().endswith("|")


def separator(cells):
    return all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def matches(content, location):
    if normalize(location["text"]) in normalize(content):
        return True
    if location.get("matching_mode") != "ordered_same_table_rows":
        return False
    spans = location["required_spans"]
    required = [row(s) for s in spans if is_row(s)]
    context = [normalize(s) for s in spans if not is_row(s)]
    if len(required) < 2:
        return False
    for block in re.finditer(r"(?m)(?:^[ \t]*\|[^\n]*\|[ \t]*(?:\n|$))+", content):
        rows = [row(line) for line in block.group().splitlines()]
        if len(rows) < 3 or rows[0] != required[0]:
            continue
        if [i for i, r in enumerate(rows) if separator(r)] != [1]:
            continue
        if any(len(r) != len(rows[0]) for r in rows):
            continue
        prefix = content[: block.start()].rstrip()
        # Require annotated context immediately before this table.
        if context and not normalize(prefix).endswith(" ".join(context)):
            continue
        remaining = iter(rows[2:])
        if all(any(r == target for r in remaining) for target in required[1:]):
            return True
    return False


def supports(payload, location):
    return (
        payload["accession"] == location["accession"]
        and bool(
            set(payload["source_element_ids"]) & set(location["source_element_ids"])
        )
        and matches(payload["content"], location)
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    benchmark = root / "data/benchmark/dev.jsonl"
    draft = root / "data/benchmark/minimal_evidence_draft_v1.json"
    results = (
        root
        / "data/processed/evaluation/offline_reranking_v2"
        / "temporal_hybrid_rerank_50_v2.jsonl"
    )
    assert (
        sha(benchmark)
        == "a12f39bbf3a67d63e2c1ab85f3a846df89ef7775c37add1d23fd067be9c94a5c"
    )
    assert (
        sha(draft) == "03f23c81d021c3a4e8f7e17cd57ee8c5fb0246fd210a4c0c8684b66a6b6587c1"
    )
    assert (
        sha(results)
        == "62370d09f9bfafcef248c450b82cd5b87cdb29d500aaaa0545af2ec9dfbb17d3"
    )
    original = [
        q
        for q in map(json.loads, benchmark.read_text(encoding="utf-8").splitlines())
        if q["answerable"]
    ]
    annotations = json.loads(draft.read_text(encoding="utf-8"))["questions"]
    retrieved = list(map(json.loads, results.read_text(encoding="utf-8").splitlines()))
    assert len(original) == len(annotations) == len(retrieved) == 34
    details = []
    sources = {}
    unverified = []
    count = 0
    for q, a, r in zip(original, annotations, retrieved, strict=True):
        assert q["question_id"] == a["question_id"] == r["question_id"]
        assert {k: v for k, v in q.items() if k != "gold_evidence"} == {
            k: v for k, v in a.items() if k != "gold_evidence"
        }
        assert [p["rank"] for p in r["results"]] == list(range(1, 11))
        units = []
        for old, new in zip(q["gold_evidence"], a["gold_evidence"], strict=True):
            assert old["unit_id"] == new["unit_id"]
            valid = []
            for loc, revised in zip(old["locations"], new["locations"], strict=True):
                count += 1
                assert loc == {
                    k: v
                    for k, v in revised.items()
                    if k not in {"required_spans", "matching_mode"}
                }
                assert revised["required_spans"] and all(
                    normalize(s) in normalize(loc["text"])
                    for s in revised["required_spans"]
                )
                accession = loc["accession"]
                if accession not in sources:
                    path = (
                        root / "data/processed/corpus_v1/parsed" / f"{accession}.json"
                    )
                    doc = json.loads(path.read_text(encoding="utf-8"))
                    sources[accession] = {
                        e["id"]: e["content"]
                        for p in doc["pages"]
                        for e in p["elements"]
                    }
                elements = sources[accession]
                assert all(i in elements for i in loc["source_element_ids"])
                if any(
                    matches(elements[i], revised) for i in loc["source_element_ids"]
                ):
                    valid.append(revised)
                else:
                    unverified.append(
                        [
                            q["question_id"],
                            old["unit_id"],
                            accession,
                            loc["source_element_ids"],
                        ]
                    )
            strict = [
                p["rank"]
                for p in r["results"]
                if any(supports(p["payload"], loc) for loc in old["locations"])
            ]
            revised_ranks = [
                p["rank"]
                for p in r["results"]
                if any(supports(p["payload"], loc) for loc in valid)
            ]
            units.append(
                {
                    "unit_id": old["unit_id"],
                    "strict_ranks": strict,
                    "verified_span_ranks": revised_ranks,
                }
            )
        details.append({"question_id": q["question_id"], "units": units})
    assert count == 69 and sum(len(d["units"]) for d in details) == 51
    metrics = {}
    for key in ("strict_ranks", "verified_span_ranks"):
        metrics[key] = {
            f"recall_at_{k}": statistics.mean(
                sum(any(rank <= k for rank in u[key]) for u in d["units"])
                / len(d["units"])
                for d in details
            )
            for k in (5, 10)
        }
    assert abs(metrics["strict_ranks"]["recall_at_5"] - 0.8088235294117647) < 1e-12
    assert abs(metrics["strict_ranks"]["recall_at_10"] - 0.8382352941176471) < 1e-12
    output = {
        "status": "retrospective_draft_annotations",
        "benchmark_sha256": sha(benchmark),
        "annotations_sha256": sha(draft),
        "retrieval_sha256": sha(results),
        "verified_locations": count - len(unverified),
        "unverified_locations": unverified,
        "metrics": metrics,
        "questions": details,
    }
    path = root / "results/minimal_evidence_v2.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in output.items() if k != "questions"}, indent=2))
    print("DETERMINISTIC EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
