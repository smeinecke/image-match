"""Migrate an existing image-match index to a hybrid OpenSearch k-NN index.

Copies documents from an Elasticsearch or OpenSearch index (word-overlap
layout) into a new OpenSearch index whose 'signature' field is mapped as
knn_vector. All other fields keep dynamic mapping, so the classic word
drivers continue to work on the migrated index.

Documents are copied with helpers.scan + helpers.bulk, preserving _id, so
re-running is idempotent. The source index is never modified unless
--delete-source is given after a successful verification.

Usage:
    uv run python tools/migrate_to_knn.py \
        --source-url http://localhost:9200 --source-index images \
        --target-url http://localhost:9201 --target-index images_knn

    # large indexes: fan out with parallel sliced scrolls (e.g. one per shard)
    uv run python tools/migrate_to_knn.py ... --slices 8

Requires image-match plus the relevant client extras
(image-match2[elasticsearch] and/or image-match2[opensearch]).
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

if TYPE_CHECKING:
    from opensearchpy import OpenSearch


def detect_server(client: Any) -> tuple[str, int | None]:
    """Return (server_type, major_version) based on cluster info()."""
    info = client.info()
    version = info.get("version", {})
    number = str(version.get("number", ""))
    major = int(number.split(".", 1)[0]) if number[:1].isdigit() else None
    server_type = "opensearch" if version.get("distribution") == "opensearch" else "elasticsearch"
    return server_type, major


def detect_server_type(client: Any) -> str:
    """Return 'opensearch' or 'elasticsearch' based on cluster info()."""
    return detect_server(client)[0]


def make_client(url: str, server_type: str, timeout: int = 30) -> Any:
    """Construct a client for the given server type.

    Retries on timeout are enabled — long scroll/bulk requests on a loaded
    cluster occasionally exceed the default 10s read timeout, and a single
    timeout must not kill a multi-hour migration.
    """
    if server_type == "opensearch":
        try:
            from opensearchpy import OpenSearch
        except ImportError as e:
            raise SystemExit("opensearch-py is required: pip install image-match2[opensearch]") from e
        return OpenSearch(url, timeout=timeout, retry_on_timeout=True, max_retries=3)
    try:
        from elasticsearch import Elasticsearch
    except ImportError as e:
        raise SystemExit("elasticsearch is required: pip install image-match2[elasticsearch]") from e
    # The pinned elasticsearch-py 7.x transport uses 'timeout'. It accepts
    # unknown kwargs silently, so probing for TypeError cannot detect the
    # newer 'request_timeout' spelling.
    return Elasticsearch(url, timeout=timeout, retry_on_timeout=True, max_retries=3)


def _redact_url(url: str) -> str:
    """Redact embedded userinfo before writing a URL to migration logs."""
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    host_port = parts.netloc.rsplit("@", 1)[1]
    return urlunsplit(parts._replace(netloc=f"***:***@{host_port}"))


def _strict_json_equal(left: Any, right: Any) -> bool:
    """Compare decoded JSON values without Python numeric/boolean type coercion."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_strict_json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_strict_json_equal(a, b) for a, b in zip(left, right))
    return bool(left == right)


def _helpers_for(client: Any) -> tuple[Any, Any]:
    """Pick (scan, bulk) helpers matching the client's library."""
    if any(cls.__module__.startswith("opensearchpy") for cls in type(client).__mro__):
        from opensearchpy.helpers import bulk, scan
    else:
        from elasticsearch.helpers import bulk, scan
    return scan, bulk


def _bulk_error_types() -> tuple[type[Exception], ...]:
    """Collect the retryable bulk/transport error classes of installed clients.

    Doc-level bulk failures (e.g. a shard briefly unavailable during
    relocation) and transport errors after the client's own retries are
    transient during long migrations — the batch is re-sent as-is, which is
    safe because every action preserves the source _id (idempotent upsert).
    """
    error_types: list[type[Exception]] = []
    for mod_name, attr in (
        ("opensearchpy.helpers", "BulkIndexError"),
        ("opensearchpy", "TransportError"),
        ("elasticsearch.helpers", "BulkIndexError"),
        ("elasticsearch", "TransportError"),
    ):
        try:
            error_types.append(getattr(importlib.import_module(mod_name), attr))
        except (ImportError, AttributeError):
            continue
    return tuple(error_types)


def _resilient_call(fn: Any, *args: Any, max_attempts: int = 10, **kwargs: Any) -> Any:
    """Retry fn(*args, **kwargs) with exponential backoff on transient failures."""
    error_types = _bulk_error_types()
    for attempt in range(max_attempts):
        try:
            return fn(*args, **kwargs)
        except error_types:
            if attempt == max_attempts - 1:
                raise
            time.sleep(min(5 * 2**attempt, 120))
    raise AssertionError("unreachable")


def _resilient_bulk(bulk: Any, client: Any, actions: list[dict[str, Any]], max_attempts: int = 10) -> tuple[int, Any]:
    """helpers.bulk with exponential-backoff retry on transient failures."""
    return _resilient_call(bulk, client, actions, max_attempts=max_attempts)


def _validate_existing_knn_mapping(client: Any, index: str, dimension: int) -> dict[str, Any]:
    """Require an existing migration target to have the expected knn_vector mapping."""
    response = client.indices.get_mapping(index=index)
    index_mapping = response.get(index)
    if index_mapping is None and response:
        index_mapping = next(iter(response.values()))
    signature_mapping = (index_mapping or {}).get("mappings", {}).get("properties", {}).get("signature", {})
    try:
        actual_dimension = int(signature_mapping.get("dimension"))
    except (TypeError, ValueError):
        actual_dimension = None
    if signature_mapping.get("type") != "knn_vector" or actual_dimension != dimension:
        raise ValueError(f"target index '{index}' does not map 'signature' as a knn_vector with dimension {dimension}")
    return signature_mapping


def _engine_space(signature_mapping: dict[str, Any]) -> tuple[str | None, str | None]:
    """Extract normalized engine and space values from a knn_vector mapping."""
    method = signature_mapping.get("method") or {}
    if not isinstance(method, dict):
        method = {}
    engine = method.get("engine")
    space_type = method.get("space_type") or signature_mapping.get("space_type")
    return (
        str(engine).lower() if engine is not None else None,
        str(space_type).lower() if space_type is not None else None,
    )


def _reject_incompatible_faiss_cosine(server_type: str, major: int | None, engine: str | None, space_type: str | None) -> None:
    """Reject a combination whose stored vector cannot be rescored correctly."""
    if server_type == "opensearch" and major is not None and major >= 3 and engine == "faiss" and space_type == "cosinesimil":
        raise ValueError(
            "engine 'faiss' with space_type 'cosinesimil' is not supported on OpenSearch 3+ targets: "
            "OpenSearch normalizes the stored signature vector, breaking client-side normalized-distance rescoring - "
            "use engine 'lucene' for cosinesimil or keep faiss with the default 'l2' space"
        )


def _concrete_index_names(client: Any, index: str) -> set[str]:
    """Resolve an index or alias to its concrete backing index names."""
    if not client.indices.exists(index=index):
        return set()
    return set(client.indices.get(index=index).keys())


def _same_cluster_clients(source_client: Any, target_client: Any) -> bool:
    """Return whether two clients are the same object or cluster UUID."""
    if source_client is target_client:
        return True

    def cluster_uuid(client: Any) -> str | None:
        value = client.info().get("cluster_uuid")
        return value if isinstance(value, str) and value else None

    source_uuid = cluster_uuid(source_client)
    return source_uuid is not None and source_uuid == cluster_uuid(target_client)


def _same_physical_index(
    source_client: Any,
    target_client: Any,
    source_index: str,
    target_index: str,
    source_concrete: set[str] | None = None,
    target_concrete: set[str] | None = None,
) -> bool:
    """Best-effort detection of a migration whose source and target are identical.

    Index names alone are insufficient for the destructive --delete-source
    path: either name may be an alias. When both clients refer to the same
    cluster, resolve both names to their concrete backing indexes and reject
    any overlap.
    """
    if not _same_cluster_clients(source_client, target_client):
        return False
    if source_index == target_index:
        return True

    if source_concrete is None:
        source_concrete = _concrete_index_names(source_client, source_index)
    if target_concrete is None:
        target_concrete = _concrete_index_names(target_client, target_index)
    return bool(source_concrete & target_concrete)


def _require_single_index_name(index: str, role: str) -> None:
    """Reject index expressions that can expand to multiple concrete indexes."""
    if not index or any(char in index for char in "*?,"):
        raise ValueError(f"{role} index must be a single concrete index or alias, not an index pattern")


def migrate_index(
    source_client: Any,
    target_client: OpenSearch,
    source_index: str,
    target_index: str,
    dimension: int = 648,
    engine: str = "lucene",
    space_type: str = "l2",
    data_type: str = "float",
    batch_size: int = 500,
    slices: int = 1,
    skip_existing: bool = False,
) -> dict[str, int]:
    """Copy documents from a word-overlap index into a new k-NN index.

    Args:
        source_client: an elasticsearch.Elasticsearch or opensearchpy.OpenSearch client
        target_client: an opensearchpy.OpenSearch client for the destination
        source_index: index name to read from
        target_index: index name to create and write to
        dimension: required signature vector length (648 for default n_grid=9)
        engine: knn engine for the target mapping (default 'lucene');
            'nmslib' is rejected when the target is OpenSearch 3+
        space_type: vector space for the target mapping (default 'l2')
        data_type: knn_vector data type — 'float' (default) or 'byte'
        batch_size: bulk request batch size (default 500)
        slices: number of parallel sliced scrolls (default 1 — sequential).
            >1 fans the scan out across N threads; matching the source index's
            shard count is a reasonable choice. Both clients are thread-safe.
        skip_existing: resume mode — each batch is filtered through an mget on
            the target so already-migrated _ids are not re-indexed. Cheap reads
            instead of expensive k-NN writes; makes restarts after a crash
            nearly free.

    Returns:
        a stats dict {scanned, indexed, skipped, invalid, already_existing};
        skipped is the total of invalid and already_existing documents

    """
    from image_match.opensearch_knn_driver import knn_index_body

    _require_single_index_name(source_index, "source")
    _require_single_index_name(target_index, "target")
    if dimension < 1:
        raise ValueError(f"dimension must be a positive integer (got {dimension!r})")
    if batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer (got {batch_size!r})")
    if slices < 1:
        raise ValueError(f"slices must be a positive integer (got {slices!r})")

    scan, _ = _helpers_for(source_client)
    _, target_bulk = _helpers_for(target_client)

    same_cluster = _same_cluster_clients(source_client, target_client)
    if same_cluster and source_index == target_index:
        raise ValueError("source and target refer to the same index; choose a distinct target index")

    source_concrete = _concrete_index_names(source_client, source_index)
    target_concrete = _concrete_index_names(target_client, target_index)
    if len(source_concrete) != 1:
        raise ValueError("source index must resolve to exactly one concrete index or single-index alias")
    if len(target_concrete) > 1:
        raise ValueError("target index must resolve to at most one concrete index or single-index alias")
    if _same_physical_index(
        source_client,
        target_client,
        source_index,
        target_index,
        source_concrete=source_concrete,
        target_concrete=target_concrete,
    ):
        raise ValueError("source and target refer to the same index; choose a distinct target index")

    target_type, target_major = detect_server(target_client)
    if target_concrete:
        signature_mapping = _validate_existing_knn_mapping(target_client, target_index, dimension)
        _reject_incompatible_faiss_cosine(target_type, target_major, *_engine_space(signature_mapping))
        print(f"target index '{target_index}' already exists — appending into it")
    else:
        if target_type == "opensearch" and target_major is not None and target_major >= 3 and engine == "nmslib":
            raise ValueError("engine 'nmslib' is not supported on OpenSearch 3+ (blocked for new indexes since 3.0) — use 'lucene' or 'faiss'")
        _reject_incompatible_faiss_cosine(target_type, target_major, engine.lower(), space_type.lower())
        target_client.indices.create(index=target_index, body=knn_index_body(dimension, engine, space_type, data_type))

    def _migrate_slice(slice_id: int | None) -> dict[str, int]:
        stats = {"scanned": 0, "indexed": 0, "skipped": 0, "invalid": 0, "already_existing": 0}
        actions: list[dict[str, Any]] = []

        def flush() -> None:
            if not actions:
                return
            batch = actions
            if skip_existing:
                # mget doc entries may carry an "error" instead of "found"
                # when a shard is briefly unavailable - treat those as missing
                # so the doc is re-bulked (idempotent upsert).
                existing_sources = {
                    d["_id"]: d.get("_source")
                    for d in _resilient_call(target_client.mget, index=target_index, body={"ids": [a["_id"] for a in batch]})["docs"]
                    if d.get("found")
                }
                # An id collision in a pre-existing target is not proof that the
                # document was migrated intact. Reindex it unless the content is
                # exactly the source document; otherwise resume mode could
                # preserve incomplete or unrelated data forever.
                intact = {a["_id"] for a in batch if _strict_json_equal(a["_source"], existing_sources.get(a["_id"]))}
                stats["skipped"] += len(intact)
                stats["already_existing"] += len(intact)
                batch = [a for a in batch if a["_id"] not in intact]
            if batch:
                ok, _ = _resilient_bulk(target_bulk, target_client, batch)
                stats["indexed"] += ok
            actions.clear()

        query: dict[str, Any] = {"query": {"match_all": {}}}
        if slice_id is not None:
            query["slice"] = {"id": slice_id, "max": slices}

        for hit in scan(source_client, index=source_index, query=query, _source=True, preserve_order=False):
            stats["scanned"] += 1
            doc = hit["_source"]
            sig = doc.get("signature")
            if not isinstance(sig, list) or len(sig) != dimension:
                stats["skipped"] += 1
                stats["invalid"] += 1
                continue
            actions.append({"_index": target_index, "_id": hit["_id"], "_source": doc})
            if len(actions) >= batch_size:
                flush()
        flush()
        return stats

    if slices <= 1:
        stats = _migrate_slice(None)
    else:
        from concurrent.futures import ThreadPoolExecutor

        stats = {"scanned": 0, "indexed": 0, "skipped": 0, "invalid": 0, "already_existing": 0}
        with ThreadPoolExecutor(max_workers=slices) as pool:
            for slice_stats in pool.map(_migrate_slice, range(slices)):
                for key in stats:
                    stats[key] += slice_stats[key]

    target_client.indices.refresh(index=target_index)
    return stats


def _delete_index_resolving_alias(client: Any, index: str) -> str:
    """Delete a single concrete index or single-index alias and return its name."""
    concrete = _concrete_index_names(client, index)
    if len(concrete) != 1:
        raise ValueError("source index no longer resolves to exactly one concrete index; refusing deletion")
    concrete_index = next(iter(concrete))
    client.indices.delete(index=concrete_index)
    return concrete_index


def verify_migration(
    source_client: Any,
    target_client: Any,
    source_index: str,
    target_index: str,
    dimension: int,
    batch_size: int = 1000,
) -> dict[str, int]:
    """Verify that every valid source document id exists intact in the target.

    This is deliberately more thorough than verify_index: it is used before
    destructive source cleanup and trades a second scan for per-id completeness.
    """
    scan, _ = _helpers_for(source_client)
    report = {"valid": 0, "invalid": 0, "missing": 0, "bad": 0}
    pending: dict[Any, dict[str, Any]] = {}

    def flush() -> None:
        if not pending:
            return
        response = _resilient_call(target_client.mget, index=target_index, body={"ids": list(pending)})
        for doc in response["docs"]:
            if not doc.get("found"):
                report["missing"] += 1
                continue
            if not _strict_json_equal(doc.get("_source"), pending.get(doc.get("_id"))):
                report["bad"] += 1
        pending.clear()

    for hit in scan(
        source_client,
        index=source_index,
        query={"query": {"match_all": {}}},
        _source=True,
        preserve_order=False,
    ):
        source_doc = hit.get("_source") or {}
        signature = source_doc.get("signature")
        if not isinstance(signature, list) or len(signature) != dimension:
            report["invalid"] += 1
            continue
        report["valid"] += 1
        pending[hit["_id"]] = source_doc
        if len(pending) >= batch_size:
            flush()
    flush()
    return report


def verify_index(client: Any, index: str, dimension: int, sample_size: int = 100) -> bool:
    """Check that every sampled doc in `index` carries a signature of `dimension`."""
    count = client.count(index=index)["count"]
    res = client.search(index=index, body={"size": sample_size, "query": {"match_all": {}}}, _source=["signature"])
    hits = res["hits"]["hits"]
    bad = [
        h["_id"] for h in hits if not isinstance(h.get("_source", {}).get("signature"), list) or len(h.get("_source", {}).get("signature") or []) != dimension
    ]
    print(f"verified {index}: {count} docs, sampled {len(hits)}, {len(bad)} with bad/missing signature")
    return not bad


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source-url",
        required=True,
        help="e.g. http://localhost:9200",
    )
    parser.add_argument(
        "--source-index",
        required=True,
    )
    parser.add_argument(
        "--source-type",
        choices=["auto", "es", "os"],
        default="auto",
        help="default: auto-detect via cluster info",
    )
    parser.add_argument(
        "--target-url",
        required=True,
        help="e.g. http://localhost:9201 (OpenSearch)",
    )
    parser.add_argument(
        "--target-index",
        required=True,
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=648,
        help="signature length (648 for default n_grid=9)",
    )
    parser.add_argument(
        "--engine",
        default="lucene",
        choices=["lucene", "faiss", "nmslib"],
        help="knn engine (default lucene); nmslib is not available on OpenSearch 3+ targets",
    )
    parser.add_argument(
        "--space-type",
        default="l2",
        help="l2, cosinesimil, innerproduct, hamming (engine-dependent)",
    )
    parser.add_argument(
        "--data-type",
        default="float",
        choices=["float", "byte"],
        help="knn_vector data type; 'byte' stores int8 signatures losslessly at 4x smaller footprint",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--slices",
        type=int,
        default=1,
        help="parallel sliced scrolls (default 1; try matching the source shard count)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="per-request timeout in seconds for both clients (default 30)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="resume mode: mget-filter each batch so already-migrated _ids are not re-indexed",
    )
    parser.add_argument(
        "--delete-source",
        action="store_true",
        help="delete the source index after successful verification",
    )
    args = parser.parse_args(argv)

    # build the source client, auto-detecting the server type if requested
    if args.source_type == "auto":
        probe = make_client(args.source_url, "opensearch", timeout=args.timeout)
        args.source_type = "os" if detect_server_type(probe) == "opensearch" else "es"
        probe.close()
        print(f"auto-detected source type: {args.source_type}")

    source = make_client(args.source_url, "opensearch" if args.source_type == "os" else "elasticsearch", timeout=args.timeout)
    target = make_client(args.target_url, "opensearch", timeout=args.timeout)

    src_type, src_major = detect_server(source)
    dst_type, dst_major = detect_server(target)
    print(
        f"migrating {args.source_index} @ {_redact_url(args.source_url)} ({src_type} {src_major}) -> "
        f"{args.target_index} @ {_redact_url(args.target_url)} ({dst_type} {dst_major})"
    )
    stats = migrate_index(
        source,
        target,
        args.source_index,
        args.target_index,
        dimension=args.dimension,
        engine=args.engine,
        space_type=args.space_type,
        data_type=args.data_type,
        batch_size=args.batch_size,
        slices=args.slices,
        skip_existing=args.skip_existing,
    )
    print(f"done: {stats}")

    accounted = stats["indexed"] + stats.get("invalid", 0) + stats.get("already_existing", 0)
    if accounted != stats["scanned"]:
        print(
            f"migration incomplete: scanned {stats['scanned']} but only indexed {stats['indexed']}, "
            f"skipped {stats.get('invalid', 0)} invalid and {stats.get('already_existing', 0)} existing documents",
            file=sys.stderr,
        )
        return 1

    if args.delete_source and stats.get("invalid", 0):
        print(
            f"refusing to delete source: {stats['invalid']} documents could not be migrated",
            file=sys.stderr,
        )
        return 1

    if not verify_index(target, args.target_index, args.dimension):
        print("verification FAILED — target index left in place for inspection", file=sys.stderr)
        return 1

    if args.delete_source:
        report = verify_migration(source, target, args.source_index, args.target_index, args.dimension)
        print(f"destructive-cleanup verification: {report}")
        if report["invalid"] or report["missing"] or report["bad"]:
            print("refusing to delete source: target is not a complete migrated copy", file=sys.stderr)
            return 1
        deleted_index = _delete_index_resolving_alias(source, args.source_index)
        print(f"deleting source index {deleted_index}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
