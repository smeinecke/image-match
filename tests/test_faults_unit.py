"""Fault-injection and negative-path tests — backend failures, malformed
responses, and invalid inputs. All mocked; no services needed.

These tests document the error contracts: driver methods let backend
exceptions propagate, helpers raise KeyError on malformed records/hits, and
the mongo worker reports cursor failures through its result queue.
"""

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from .test_drivers_unit import _async_es, _es_hits, _mongo_collection, _rec


def _migration_tool():
    # imported as a package module (not spec_from_file_location) so mutmut's
    # test-mapping can associate these tests with tools/migrate_to_knn.py
    import tools.migrate_to_knn

    return tools.migrate_to_knn


# --- ES / OpenSearch: backend failures propagate ---------------------------


def test_es_search_error_propagates():
    from image_match.elasticsearch_driver import SignatureES

    es = MagicMock()
    es.search.side_effect = ConnectionError("cluster unreachable")
    ses = SignatureES(es)
    with pytest.raises(ConnectionError):
        ses.search_single_record(_rec())


def test_es_insert_error_propagates():
    from image_match.elasticsearch_driver import SignatureES

    es = MagicMock()
    es.index.side_effect = RuntimeError("index write rejected")
    ses = SignatureES(es)
    with pytest.raises(RuntimeError, match="rejected"):
        ses.insert_single_record(_rec())


def test_es_delete_error_propagates_midway():
    from image_match.elasticsearch_driver import SignatureES

    es = MagicMock()
    es.search.return_value = {"hits": {"hits": [{"_id": "keep", "_source": {"path": "p"}}, {"_id": "del", "_source": {"path": "p"}}]}}
    es.delete.side_effect = RuntimeError("delete failed")
    with pytest.raises(RuntimeError, match="delete failed"):
        SignatureES(es).delete_duplicates("p")
    # 'keep' is preserved (skipped), only the duplicate delete was attempted
    es.delete.assert_called_once()
    assert es.delete.call_args.kwargs["id"] == "del"


def test_es_malformed_response_missing_hits():
    from image_match.elasticsearch_driver import SignatureES

    es = MagicMock()
    es.search.return_value = {"hits": {}}  # no "hits" list
    with pytest.raises(KeyError):
        SignatureES(es).search_single_record(_rec())


def test_es_hit_missing_signature():
    from image_match.elasticsearch_driver import SignatureES

    es = MagicMock()
    es.search.return_value = {"hits": {"hits": [{"_id": "x", "_source": {"path": "p"}}]}}
    with pytest.raises(KeyError):
        SignatureES(es).search_single_record(_rec())


def test_es_record_missing_signature():
    from image_match.elasticsearch_driver import SignatureES

    es = MagicMock()
    es.search.return_value = _es_hits()
    rec = _rec()
    del rec["signature"]
    with pytest.raises(KeyError):
        SignatureES(es).search_single_record(rec)


def test_es_delete_duplicates_no_hits():
    from image_match.elasticsearch_driver import SignatureES

    es = MagicMock()
    es.search.return_value = {"hits": {"hits": []}}
    SignatureES(es).delete_duplicates("nothing-here")
    es.delete.assert_not_called()


# --- k-NN driver ----------------------------------------------------------


def test_knn_search_error_propagates():
    from image_match.opensearch_knn_driver import SignatureOpenSearchKNN

    client = MagicMock()
    client.search.side_effect = ConnectionError("down")
    with pytest.raises(ConnectionError):
        SignatureOpenSearchKNN(client).search_single_record(_rec())


def test_knn_hit_missing_signature():
    from image_match.opensearch_knn_driver import format_knn_hits

    hits = [{"_id": "x", "_score": 1.0, "_source": {"path": "p"}}]
    with pytest.raises(KeyError):
        format_knn_hits(hits, np.zeros(64), 0.45)


def test_build_knn_query_empty_signature():
    """No client-side validation — the server will reject; document the shape."""
    from image_match.opensearch_knn_driver import build_knn_query

    body = build_knn_query([], k=5)
    assert body["query"]["knn"]["signature"] == {"vector": [], "k": 5}


# --- async drivers ---------------------------------------------------------


async def test_async_es_search_error_propagates():
    pytest.importorskip("aiohttp", reason="async extras not installed")
    from image_match.elasticsearch_async_driver import AsyncSignatureES

    es = _async_es()
    es.search = AsyncMock(side_effect=ConnectionError("down"))
    ses = AsyncSignatureES(es)
    with pytest.raises(ConnectionError):
        await ses.search_single_record(_rec())


async def test_async_es_insert_error_propagates():
    pytest.importorskip("aiohttp", reason="async extras not installed")
    from image_match.elasticsearch_async_driver import AsyncSignatureES

    es = _async_es()
    es.index = AsyncMock(side_effect=RuntimeError("write failed"))
    with pytest.raises(RuntimeError, match="write failed"):
        await AsyncSignatureES(es).insert_single_record(_rec())


async def test_async_knn_gather_propagates_first_error():
    pytest.importorskip("opensearchpy", reason="opensearch extra not installed")
    pytest.importorskip("aiohttp", reason="async extras not installed")
    from image_match.opensearch_knn_async_driver import AsyncSignatureOpenSearchKNN

    client = _async_es()
    client.search = AsyncMock(side_effect=RuntimeError("boom"))
    ses = AsyncSignatureOpenSearchKNN(client)
    with pytest.raises(RuntimeError, match="boom"):
        await ses.search_image("test.jpg", all_orientations=True)


# --- MongoDB: worker-death contract and timeout ----------------------------


def test_mongo_worker_find_error_reported_through_queue():
    """Worker exceptions must reach the consumer through the result queue."""
    from queue import Queue

    from image_match.mongodb_driver import get_next_match

    rq = Queue()
    coll = MagicMock()
    coll.find.side_effect = RuntimeError("cursor died")
    get_next_match(rq, {"simple_word_0": 5}, coll, np.zeros(64))
    outcome = rq.get(timeout=5)
    assert isinstance(outcome, RuntimeError)
    assert str(outcome) == "cursor died"
    assert rq.empty()


def test_mongo_worker_doc_missing_signature():
    """A malformed doc is reported as a worker failure instead of a false empty result."""
    from queue import Queue

    from image_match.mongodb_driver import get_next_match

    rq = Queue()
    coll = MagicMock()
    coll.find.return_value.limit.return_value = iter([{"_id": "m1", "path": "p.jpg"}])  # no signature
    get_next_match(rq, {"simple_word_0": 5}, coll, np.zeros(64))
    outcome = rq.get(timeout=5)
    assert isinstance(outcome, KeyError)
    assert rq.empty()


def test_mongo_search_worker_error_propagates():
    """A backend failure in a worker thread must not become a false empty result."""
    from image_match.mongodb_driver import SignatureMongo

    coll = _mongo_collection(docs=[{"simple_word_0": 0}])
    coll.find.side_effect = RuntimeError("cursor died")
    ses = SignatureMongo(coll)
    ses.index_names = ["simple_word_0"]

    with pytest.raises(RuntimeError, match="cursor died"):
        ses.search_single_record(_rec(), n_parallel_words=1)


def test_mongo_search_process_timeout_returns_partial():
    """A hung worker must not hang the search: after process_timeout the
    consumer stops waiting and returns whatever was collected."""
    from image_match.mongodb_driver import SignatureMongo

    coll = _mongo_collection(docs=[{"simple_word_0": 0}])

    def hang(*args, **kwargs):  # worker that never signals
        import time

        time.sleep(60)

    ses = SignatureMongo(coll)
    ses.index_names = ["simple_word_0"]

    import image_match.mongodb_driver as md

    orig = md.get_next_match
    md.get_next_match = hang
    try:
        r = ses.search_single_record(_rec(), process_timeout=0.05, n_parallel_words=1)
    finally:
        md.get_next_match = orig
    assert r == []


def test_mongo_search_empty_index_names():
    from image_match.mongodb_driver import SignatureMongo

    coll = _mongo_collection()
    coll.find_one.return_value = None  # no docs -> no word fields discovered
    ses = SignatureMongo(coll)
    assert ses.index_names == []
    assert ses.search_single_record(_rec()) == []


def test_mongo_insert_error_propagates():
    from image_match.mongodb_driver import SignatureMongo

    coll = _mongo_collection(docs=[{"simple_word_0": 1}])
    coll.insert_one.side_effect = RuntimeError("insert failed")
    with pytest.raises(RuntimeError, match="insert failed"):
        SignatureMongo(coll).insert_single_record(_rec())


# --- shared helpers: malformed inputs -------------------------------------


def test_dedupe_results_missing_keys():
    from image_match.signature_database_base import dedupe_results

    with pytest.raises(KeyError):
        dedupe_results([{"dist": 0.1}])  # missing "id"
    with pytest.raises(KeyError):
        dedupe_results([{"id": "a"}])  # missing "dist" for the sort


def test_normalized_distance_shape_mismatch():
    from image_match.signature_database_base import normalized_distance

    with pytest.raises(ValueError):
        normalized_distance(np.zeros((1, 4)), np.zeros(7))


def test_search_image_propagates_bad_image():
    from image_match.goldberg import CorruptImageError
    from image_match.signature_database_base import SignatureDatabaseBase

    class Stub(SignatureDatabaseBase):
        def search_single_record(self, rec, pre_filter=None, **kw):
            return []

        def insert_single_record(self, rec, **kw):
            pass

    with pytest.raises(CorruptImageError):
        Stub().search_image(b"not an image", bytestream=True)


def test_search_image_worker_exception_propagates():
    from image_match.signature_database_base import SignatureDatabaseBase

    class Stub(SignatureDatabaseBase):
        def search_single_record(self, rec, pre_filter=None, **kw):
            raise RuntimeError("worker exploded")

        def insert_single_record(self, rec, **kw):
            pass

    with pytest.raises(RuntimeError, match="worker exploded"):
        Stub().search_image("test.jpg", all_orientations=True, n_threads=4)


def test_build_word_query_no_words():
    """A record with no simple_word_* fields must fail closed, not match every document."""
    from image_match.elasticsearch_driver import build_word_query

    body = build_word_query({"path": "p", "signature": []})
    assert body["query"] == {"match_none": {}}


# --- migration tool --------------------------------------------------------


def _fake_clients():
    source = MagicMock()
    source.__class__ = type("FakeES", (), {"__module__": "elasticsearch.client"})
    target = MagicMock()
    source.indices.exists.return_value = True
    source.indices.get.return_value = {"src": {}}
    target.__class__ = type("FakeOS", (), {"__module__": "opensearchpy.client"})
    target.indices.exists.return_value = False
    target.info.return_value = {"version": {"distribution": "opensearch", "number": "2.19.0"}}
    return source, target


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dimension": 0}, "dimension"),
        ({"batch_size": 0}, "batch_size"),
        ({"batch_size": -1}, "batch_size"),
        ({"slices": 0}, "slices"),
    ],
)
def test_migrate_index_rejects_nonpositive_numeric_configuration(monkeypatch, kwargs, message):
    """Invalid migration tuning must fail before creating or scanning indexes."""
    mod = _migration_tool()
    source, target = _fake_clients()
    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter([]), lambda c, a: (0, [])))

    with pytest.raises(ValueError, match=message):
        mod.migrate_index(source, target, "src", "dst", **kwargs)
    target.indices.create.assert_not_called()


def test_migrate_scan_error_propagates(monkeypatch):
    mod = _migration_tool()
    source, target = _fake_clients()

    def exploding_scan(*a, **k):
        yield {"_id": "1", "_source": {"signature": [0.0] * 4, "path": "a"}}
        raise RuntimeError("scroll expired")

    monkeypatch.setattr(mod, "_helpers_for", lambda c: (exploding_scan, lambda c, a: (len(a), [])))
    with pytest.raises(RuntimeError, match="scroll expired"):
        mod.migrate_index(source, target, "src", "dst", dimension=4)


def test_migrate_bulk_errors_not_counted_as_indexed(monkeypatch):
    mod = _migration_tool()
    source, target = _fake_clients()

    hits = [{"_id": str(i), "_source": {"signature": [0.0] * 4, "path": f"{i}.jpg"}} for i in range(3)]

    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter(hits), lambda c, a: (0, [{"error": "rejected"}])))
    stats = mod.migrate_index(source, target, "src", "dst", dimension=4)
    assert stats["scanned"] == 3
    assert stats["indexed"] == 0


def test_migrate_bulk_retries_transient_failures(monkeypatch):
    """Transient bulk errors (shard unavailable, transport blips) are retried —
    a single flaky batch must not abort a multi-hour migration."""
    from opensearchpy.helpers import BulkIndexError

    mod = _migration_tool()
    source, target = _fake_clients()
    monkeypatch.setattr(mod.time, "sleep", lambda _: None)

    hits = [{"_id": "1", "_source": {"signature": [0.0] * 4, "path": "a"}}]
    calls = []

    def flaky_bulk(client, actions):
        calls.append(len(actions))
        if len(calls) == 1:
            raise BulkIndexError("1 document(s) failed to index.", [{"index": {"status": 503}}])
        return len(actions), []

    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter(hits), flaky_bulk))
    stats = mod.migrate_index(source, target, "src", "dst", dimension=4)
    assert stats["indexed"] == 1
    assert calls == [1, 1]


def test_migrate_bulk_retries_exhausted_propagates(monkeypatch):
    from opensearchpy.helpers import BulkIndexError

    mod = _migration_tool()
    source, target = _fake_clients()
    monkeypatch.setattr(mod.time, "sleep", lambda _: None)

    hits = [{"_id": "1", "_source": {"signature": [0.0] * 4, "path": "a"}}]

    def always_failing_bulk(client, actions):
        raise BulkIndexError("1 document(s) failed to index.", [{"index": {"status": 503}}])

    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter(hits), always_failing_bulk))
    with pytest.raises(BulkIndexError):
        mod.migrate_index(source, target, "src", "dst", dimension=4)


def test_migrate_skip_existing_filters_via_mget(monkeypatch):
    """Resume mode: already-indexed _ids are skipped via mget instead of
    being re-written — only missing docs hit the bulk path."""
    mod = _migration_tool()
    source, target = _fake_clients()

    hits = [{"_id": str(i), "_source": {"signature": [0.0] * 4, "path": f"{i}.jpg"}} for i in range(3)]
    target.mget.return_value = {
        "docs": [
            {"_id": "0", "found": True, "_source": hits[0]["_source"]},
            {"_id": "1", "found": False},
            {"_id": "2", "found": True, "_source": hits[2]["_source"]},
        ]
    }
    bulked = []

    def fake_bulk(client, actions):
        bulked.extend(a["_id"] for a in actions)
        return len(actions), []

    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter(hits), fake_bulk))
    stats = mod.migrate_index(source, target, "src", "dst", dimension=4, skip_existing=True)
    assert stats["scanned"] == 3
    assert stats["indexed"] == 1
    assert stats["skipped"] == 2
    assert stats["invalid"] == 0
    assert stats["already_existing"] == 2
    assert bulked == ["1"]


def test_migrate_skip_existing_tolerates_mget_error_entries(monkeypatch):
    """An mget doc entry with an "error" instead of "found" (shard briefly
    unavailable) must not crash — the doc is treated as missing and re-bulked."""
    mod = _migration_tool()
    source, target = _fake_clients()

    hits = [{"_id": str(i), "_source": {"signature": [0.0] * 4}} for i in range(2)]
    target.mget.return_value = {
        "docs": [
            {"_id": "0", "found": True, "_source": hits[0]["_source"]},
            {"_id": "1", "error": {"type": "unavailable_shards_exception"}},
        ]
    }
    bulked = []

    def fake_bulk(client, actions):
        bulked.extend(a["_id"] for a in actions)
        return len(actions), []

    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter(hits), fake_bulk))
    stats = mod.migrate_index(source, target, "src", "dst", dimension=4, skip_existing=True)
    assert stats["indexed"] == 1
    assert bulked == ["1"]


def test_migration_content_comparison_distinguishes_json_scalar_types(monkeypatch):
    """Python equality treats 1, 1.0, and True as equal; migration verification must not."""
    mod = _migration_tool()
    source, target = _fake_clients()

    source_doc = {"signature": [0.0] * 4, "metadata": {"flag": 1}}
    hits = [{"_id": "typed", "_source": source_doc}]
    target.mget.return_value = {"docs": [{"_id": "typed", "found": True, "_source": {"signature": [0.0] * 4, "metadata": {"flag": True}}}]}
    bulked = []

    def fake_bulk(client, actions):
        bulked.extend(a["_id"] for a in actions)
        return len(actions), []

    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter(hits), fake_bulk))
    stats = mod.migrate_index(source, target, "src", "dst", dimension=4, skip_existing=True)
    assert stats["already_existing"] == 0
    assert bulked == ["typed"]

    report = mod.verify_migration(source, target, "src", "dst", dimension=4)
    assert report["bad"] == 1


def test_verify_migration_detects_missing_and_bad_target_documents(monkeypatch):
    """Destructive verification must check source ids against the target, not just sample it."""
    mod = _migration_tool()
    source, target = _fake_clients()

    hits = [
        {"_id": "ok", "_source": {"signature": [0.0] * 4}},
        {"_id": "missing", "_source": {"signature": [0.0] * 4}},
        {"_id": "bad", "_source": {"signature": [0.0] * 4}},
        {"_id": "invalid", "_source": {"signature": [0.0] * 3}},
    ]

    def fake_mget(index, body):
        assert index == "dst"
        assert body == {"ids": ["ok", "missing", "bad"]}
        return {
            "docs": [
                {"_id": "ok", "found": True, "_source": {"signature": [0.0] * 4}},
                {"_id": "missing", "found": False},
                {"_id": "bad", "found": True, "_source": {"signature": [0.0] * 3}},
            ]
        }

    target.mget.side_effect = fake_mget
    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter(hits), lambda c, a: (len(a), [])))
    report = mod.verify_migration(source, target, "src", "dst", dimension=4, batch_size=10)
    assert report == {"valid": 3, "invalid": 1, "missing": 1, "bad": 1}


def test_verify_index_missing_signature():
    mod = _migration_tool()
    client = MagicMock()
    client.count.return_value = {"count": 1}
    client.search.return_value = {"hits": {"hits": [{"_id": "x", "_source": {"path": "p"}}]}}
    assert mod.verify_index(client, "idx", 648) is False


# --- migration tool: unit coverage for mutation testing ---------------------


def test_detect_server_parsing():
    """Pin the info() parsing: distribution flag, version split, major digit."""
    mod = _migration_tool()

    client = MagicMock()
    client.info.return_value = {"version": {"distribution": "opensearch", "number": "2.19.0"}}
    assert mod.detect_server(client) == ("opensearch", 2)
    client.info.assert_called_once_with()

    client.info.return_value = {"version": {"number": "7.17.13"}}
    assert mod.detect_server(client) == ("elasticsearch", 7)

    client.info.return_value = {"version": {"distribution": "opensearch", "number": "3.8.1"}}
    assert mod.detect_server(client) == ("opensearch", 3)

    # no version key at all -> elasticsearch, unknown major
    client.info.return_value = {}
    assert mod.detect_server(client) == ("elasticsearch", None)

    # non-digit version -> unknown major
    client.info.return_value = {"version": {"distribution": "opensearch", "number": "unknown"}}
    assert mod.detect_server(client) == ("opensearch", None)


def test_detect_server_type_wrapper():
    mod = _migration_tool()
    client = MagicMock()
    client.info.return_value = {"version": {"number": "8.0.0"}}
    assert mod.detect_server_type(client) == "elasticsearch"


def test_redact_url_hides_embedded_credentials():
    mod = _migration_tool()

    assert mod._redact_url("https://user:secret@example.org:9200/path?q=1") == "https://***:***@example.org:9200/path?q=1"
    assert mod._redact_url("https://example.org:9200") == "https://example.org:9200"
    assert mod._redact_url("http://localhost:9201") == "http://localhost:9201"


def test_helpers_for_dispatches_on_client_module():
    """opensearchpy clients get opensearchpy.helpers, others elasticsearch's."""
    mod = _migration_tool()

    # real instances: type() must report the fake client class
    os_client = type("FakeOS", (), {"__module__": "opensearchpy.client"})()
    es_client = type("FakeES", (), {"__module__": "elasticsearch.client"})()

    assert mod._helpers_for(os_client)[0].__module__.startswith("opensearchpy")
    assert mod._helpers_for(es_client)[0].__module__.startswith("elasticsearch")


def test_helpers_for_handles_opensearch_client_subclass():
    """Application-level OpenSearch subclasses must keep opensearch helpers."""
    pytest.importorskip("opensearchpy", reason="opensearch extra not installed")
    import opensearchpy

    mod = _migration_tool()

    class InstrumentedOpenSearch(opensearchpy.OpenSearch):
        pass

    assert mod._helpers_for(InstrumentedOpenSearch("http://localhost:1"))[0].__module__.startswith("opensearchpy")


def test_verify_index_call_args():
    """Pin count/search calls — index name, sample size, signature projection."""
    mod = _migration_tool()
    client = MagicMock()
    client.count.return_value = {"count": 2}
    client.search.return_value = {"hits": {"hits": [{"_id": "x", "_source": {"signature": [0.0] * 4}}, {"_id": "y", "_source": {"signature": [0.0] * 4}}]}}
    assert mod.verify_index(client, "idx", 4) is True
    client.count.assert_called_once_with(index="idx")
    client.search.assert_called_once_with(index="idx", body={"size": 100, "query": {"match_all": {}}}, _source=["signature"])


def test_migrate_index_scan_and_bulk_call_args(monkeypatch):
    """The scan helper must be called with the source client/index and the
    match_all query; bulk with the target client."""
    mod = _migration_tool()
    source, target = _fake_clients()
    hits = [{"_id": "1", "_source": {"signature": [0.0] * 4, "path": "a"}}]

    seen = {}
    helpers_calls = []

    def fake_scan(client, **kw):
        seen["scan_client"] = client
        seen["scan_kwargs"] = kw
        return iter(hits)

    def fake_bulk(client, actions):
        seen["bulk_client"] = client
        seen["actions"] = list(actions)
        return len(actions), []

    def fake_helpers(c):
        helpers_calls.append(c)
        return fake_scan, fake_bulk

    monkeypatch.setattr(mod, "_helpers_for", fake_helpers)
    stats = mod.migrate_index(source, target, "src", "dst", dimension=4)
    assert stats["indexed"] == 1
    assert helpers_calls == [source, target]  # source for scan, target for bulk
    assert seen["scan_client"] is source
    assert seen["bulk_client"] is target
    assert seen["scan_kwargs"] == {
        "index": "src",
        "query": {"query": {"match_all": {}}},
        "_source": True,
        "preserve_order": False,
    }
    # target existence probe and bulk action dict shape are pinned exactly
    target.indices.exists.assert_called_once_with(index="dst")
    assert seen["actions"] == [{"_index": "dst", "_id": "1", "_source": {"signature": [0.0] * 4, "path": "a"}}]


def test_migrate_index_refreshes_target_before_return(monkeypatch):
    """A completed migration leaves the target searchable for immediate verification."""
    mod = _migration_tool()
    source, target = _fake_clients()
    hits = [{"_id": "1", "_source": {"signature": [0.0] * 4, "path": "a"}}]
    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter(hits), lambda c, a: (len(a), [])))

    stats = mod.migrate_index(source, target, "src", "dst", dimension=4)
    assert stats["indexed"] == 1
    target.indices.refresh.assert_called_once_with(index="dst")


def test_migrate_index_skips_wrong_signature_shapes(monkeypatch):
    """Non-list signatures and wrong dimensions are skipped, not indexed."""
    mod = _migration_tool()
    source, target = _fake_clients()
    hits = [
        {"_id": "ok", "_source": {"signature": [0.0] * 4}},
        {"_id": "short", "_source": {"signature": [0.0] * 3}},
        {"_id": "str", "_source": {"signature": "notalist"}},
        {"_id": "missing", "_source": {}},
    ]
    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter(hits), lambda c, a: (len(a), [])))
    stats = mod.migrate_index(source, target, "src", "dst", dimension=4)
    assert stats == {"scanned": 4, "indexed": 1, "skipped": 3, "invalid": 3, "already_existing": 0}


def test_migrate_index_nmslib_guard_matrix(monkeypatch):
    """nmslib rejected only on opensearch >= 3 targets when creating the index."""
    mod = _migration_tool()

    def target_with(version):
        t = MagicMock()
        t.indices.exists.return_value = False
        t.info.return_value = {"version": version}
        return t

    source, _ = _fake_clients()
    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter([]), lambda c, a: (0, [])))

    # OS3 + nmslib -> ValueError
    with pytest.raises(ValueError, match=r"\Aengine 'nmslib' is not supported on OpenSearch"):
        mod.migrate_index(source, target_with({"distribution": "opensearch", "number": "3.0.0"}), "s", "d", engine="nmslib")
    # OS2 + nmslib -> allowed (target_type/OS version guards)
    mod.migrate_index(source, target_with({"distribution": "opensearch", "number": "2.19.0"}), "s", "d", engine="nmslib")
    # OS3 + lucene -> allowed (kills 'and' -> 'or' mutant)
    mod.migrate_index(source, target_with({"distribution": "opensearch", "number": "3.0.0"}), "s", "d", engine="lucene")
    # ES + nmslib -> allowed (kills == -> != mutant)
    mod.migrate_index(source, target_with({"number": "7.17.13"}), "s", "d", engine="nmslib")
    # unknown major + nmslib -> allowed (kills 'is not None' drop)
    mod.migrate_index(source, target_with({"distribution": "opensearch", "number": "unknown"}), "s", "d", engine="nmslib")


def test_migrate_index_existing_target_rejects_non_knn_mapping(monkeypatch):
    """Appending into a plain index must fail before it can be mistaken for a k-NN migration."""
    mod = _migration_tool()
    source, target = _fake_clients()
    target.indices.exists.return_value = True
    target.indices.get.return_value = {"dst": {}}
    target.indices.get_mapping.return_value = {"dst": {"mappings": {"properties": {}}}}
    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter([]), lambda c, a: (0, [])))

    with pytest.raises(ValueError, match="knn_vector"):
        mod.migrate_index(source, target, "src", "dst", dimension=4)


def test_migrate_index_existing_target_skips_nmslib_check(monkeypatch):
    """Appending into an existing index must not trip the engine guard."""
    mod = _migration_tool()
    source, target = _fake_clients()
    target.indices.exists.return_value = True  # index already exists
    target.indices.get.return_value = {"dst": {}}
    target.indices.get_mapping.return_value = {"dst": {"mappings": {"properties": {"signature": {"type": "knn_vector", "dimension": 648}}}}}
    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter([]), lambda c, a: (0, [])))
    # OS3 target + nmslib but index exists -> no error, no create
    stats = mod.migrate_index(source, target, "src", "dst", engine="nmslib")
    assert stats == {"scanned": 0, "indexed": 0, "skipped": 0, "invalid": 0, "already_existing": 0}
    target.indices.create.assert_not_called()


def test_verify_index_rejects_non_list_signature_even_with_matching_length():
    """Verification must apply the same signature shape contract as migration."""
    mod = _migration_tool()
    client = MagicMock()
    client.count.return_value = {"count": 1}
    client.search.return_value = {"hits": {"hits": [{"_id": "x", "_source": {"signature": "x" * 4}}]}}

    assert mod.verify_index(client, "idx", 4) is False


def test_verify_index_default_sample_size():
    mod = _migration_tool()
    client = MagicMock()
    client.count.return_value = {"count": 0}
    client.search.return_value = {"hits": {"hits": []}}
    assert mod.verify_index(client, "idx", 648) is True
    assert client.search.call_args.kwargs["body"]["size"] == 100


def test_migrate_index_defaults(monkeypatch):
    """Default dimension/engine/space_type/data_type/batch_size flow into the
    created index body and the bulk batching."""
    from image_match.opensearch_knn_driver import knn_index_body

    mod = _migration_tool()
    source, target = _fake_clients()
    hits = [{"_id": str(i), "_source": {"signature": [0.0] * 648, "path": f"{i}.jpg"}} for i in range(501)]
    bulk_sizes = []

    def fake_bulk(client, actions):
        bulk_sizes.append(len(actions))
        return len(actions), []

    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter(hits), fake_bulk))
    stats = mod.migrate_index(source, target, "src", "dst")
    # dimension default 648 -> all docs indexed (a 649 mutant would skip all)
    assert stats == {"scanned": 501, "indexed": 501, "skipped": 0, "invalid": 0, "already_existing": 0}
    # batch_size default 500 -> flush at 500 plus the remainder
    assert bulk_sizes == [500, 1]
    # skip_existing defaults off: resume-mode mget filtering is opt-in
    target.mget.assert_not_called()
    # engine/space_type/data_type defaults flow into the mapping body
    target.indices.create.assert_called_once_with(index="dst", body=knn_index_body(648, "lucene", "l2", "float"))

    # a non-default data_type must reach the index body (kills the kwarg drop)
    target2 = MagicMock()
    target2.__class__ = type("FakeOS", (), {"__module__": "opensearchpy.client"})
    target2.info.return_value = {"version": {"distribution": "opensearch", "number": "2.19.0"}}
    target2.indices.exists.return_value = False
    mod.migrate_index(source, target2, "src", "dst", data_type="byte")
    target2.indices.create.assert_called_once_with(index="dst", body=knn_index_body(648, "lucene", "l2", "byte"))


def test_main_verify_failure_no_delete_source(monkeypatch):
    """Verification failure -> exit 1 and the source index is left alone."""
    mod = _migration_tool()

    source = MagicMock()
    source.__class__ = type("FakeES", (), {"__module__": "elasticsearch.client"})
    source.info.return_value = {"version": {"number": "7.17.13"}}
    source.indices.exists.return_value = True
    source.indices.get.return_value = {"s": {}}
    target = MagicMock()
    target.__class__ = type("FakeOS", (), {"__module__": "opensearchpy.client"})
    target.info.return_value = {"version": {"distribution": "opensearch", "number": "2.19.0"}}
    target.indices.exists.return_value = False
    target.count.return_value = {"count": 0}
    target.search.return_value = {"hits": {"hits": [{"_id": "x", "_source": {}}]}}

    monkeypatch.setattr(mod, "make_client", lambda url, st, **kw: source if st == "elasticsearch" else target)
    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter([]), lambda c, a: (0, [])))

    rc = mod.main([
        "--source-url",
        "http://src",
        "--source-index",
        "s",
        "--source-type",
        "es",
        "--target-url",
        "http://dst",
        "--target-index",
        "d",
        "--delete-source",
    ])
    assert rc == 1
    source.indices.delete.assert_not_called()


def test_main_argparse_errors():
    mod = _migration_tool()
    with pytest.raises(SystemExit) as e:
        mod.main([])  # missing required args
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        mod.main([
            "--source-url",
            "x",
            "--source-index",
            "s",
            "--target-url",
            "y",
            "--target-index",
            "d",
            "--engine",
            "bogus",
        ])
    assert e.value.code == 2


_BASE_ARGV = [
    "--source-url",
    "http://src",
    "--source-index",
    "s",
    "--source-type",
    "es",
    "--target-url",
    "http://dst",
    "--target-index",
    "d",
]


def _main_clients(mod, monkeypatch):
    """Wire fake source/target clients and spies into the migration tool."""
    source = MagicMock()
    source.__class__ = type("FakeES", (), {"__module__": "elasticsearch.client"})
    source.info.return_value = {"version": {"number": "7.17.13"}}
    source.indices.exists.return_value = True
    source.indices.get.return_value = {"s": {}}
    target = MagicMock()
    target.__class__ = type("FakeOS", (), {"__module__": "opensearchpy.client"})
    target.info.return_value = {"version": {"distribution": "opensearch", "number": "2.19.0"}}
    target.indices.exists.return_value = False

    monkeypatch.setattr(mod, "make_client", lambda url, st, **kw: source if st == "elasticsearch" else target)
    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter([]), lambda c, a: (0, [])))
    migrate_calls = []
    verify_calls = []
    monkeypatch.setattr(mod, "migrate_index", lambda *a, **kw: migrate_calls.append((a, kw)) or {"scanned": 0, "indexed": 0, "skipped": 0})
    monkeypatch.setattr(mod, "verify_index", lambda *a, **kw: verify_calls.append((a, kw)) or True)
    return source, target, migrate_calls, verify_calls


def test_main_success_path(monkeypatch):
    """rc 0; parsed defaults flow into migrate_index and verification."""
    mod = _migration_tool()
    source, target, migrate_calls, verify_calls = _main_clients(mod, monkeypatch)

    rc = mod.main(_BASE_ARGV)
    assert rc == 0
    assert len(migrate_calls) == 1
    args, kwargs = migrate_calls[0]
    assert args[0] is source and args[1] is target
    assert args[2:] == ("s", "d")
    assert kwargs == {
        "dimension": 648,
        "engine": "lucene",
        "space_type": "l2",
        "data_type": "float",
        "batch_size": 500,
        "slices": 1,
        "skip_existing": False,
    }
    # verify_index must get (target_client, target_index, dimension)
    assert verify_calls == [((target, "d", 648), {})]
    source.indices.delete.assert_not_called()


def test_main_log_redacts_url_credentials(monkeypatch, capsys):
    """Migration logs must not leak basic-auth credentials embedded in URLs."""
    mod = _migration_tool()
    _main_clients(mod, monkeypatch)
    argv = [
        "--source-url",
        "http://user:source-secret@src",
        "--source-index",
        "s",
        "--source-type",
        "es",
        "--target-url",
        "http://user:target-secret@dst",
        "--target-index",
        "d",
    ]

    assert mod.main(argv) == 0
    out = capsys.readouterr().out
    assert "source-secret" not in out
    assert "target-secret" not in out
    assert "***:***@src" in out
    assert "***:***@dst" in out


def test_main_delete_source(monkeypatch):
    mod = _migration_tool()
    source, _target, _, _ = _main_clients(mod, monkeypatch)
    rc = mod.main([*_BASE_ARGV, "--delete-source"])
    assert rc == 0
    source.indices.delete.assert_called_once_with(index="s")


def test_main_delete_source_alias_deletes_concrete_index(monkeypatch):
    """The delete-index API cannot delete aliases; delete the verified backing index."""
    mod = _migration_tool()
    source, _target, _, _ = _main_clients(mod, monkeypatch)
    source.indices.exists.return_value = True
    source.indices.get.return_value = {"physical-images": {}}

    rc = mod.main([*_BASE_ARGV, "--delete-source"])

    assert rc == 0
    source.indices.delete.assert_called_once_with(index="physical-images")


def test_main_delete_source_refuses_invalid_source_documents(monkeypatch):
    """Unmigratable source documents must not be deleted as part of cleanup."""
    mod = _migration_tool()
    source, _target, _, _ = _main_clients(mod, monkeypatch)
    monkeypatch.setattr(
        mod,
        "migrate_index",
        lambda *a, **kw: {"scanned": 1, "indexed": 0, "skipped": 1, "invalid": 1, "already_existing": 0},
    )
    rc = mod.main([*_BASE_ARGV, "--delete-source"])
    assert rc == 1
    source.indices.delete.assert_not_called()


def test_main_verifies_after_migration(monkeypatch):
    """Verification runs only after migrate_index has completed its refresh."""
    mod = _migration_tool()
    _source, _target, _, _ = _main_clients(mod, monkeypatch)
    events = []
    monkeypatch.setattr(mod, "migrate_index", lambda *a, **kw: events.append("migrate") or {"scanned": 0, "indexed": 0, "skipped": 0})
    monkeypatch.setattr(mod, "verify_index", lambda *a, **kw: events.append("verify") or True)

    rc = mod.main(_BASE_ARGV)
    assert rc == 0
    assert events == ["migrate", "verify"]


@pytest.mark.parametrize(
    "dropped",
    ["--source-url", "--source-index", "--target-url", "--target-index"],
)
def test_main_required_args(dropped):
    """Each required flag must be enforced (kills required=False mutants)."""
    mod = _migration_tool()
    argv = [a for i, a in enumerate(_BASE_ARGV) if not (_BASE_ARGV[i - 1] == dropped or a == dropped)]
    with pytest.raises(SystemExit) as e:
        mod.main(argv)
    assert e.value.code == 2


@pytest.mark.parametrize(
    "flag,bad",
    [
        ("--source-type", "bogus"),
        ("--data-type", "bogus"),
        ("--dimension", "notanint"),
        ("--batch-size", "notanint"),
    ],
)
def test_main_arg_validation(flag, bad):
    """choices= and type=int are enforced (kills choices/type mutants)."""
    mod = _migration_tool()
    with pytest.raises(SystemExit) as e:
        mod.main([*_BASE_ARGV, flag, bad])
    assert e.value.code == 2


def test_main_auto_detect_source_type(monkeypatch):
    """Default --source-type auto probes the cluster via an opensearch client."""
    mod = _migration_tool()
    _source, _target, _, _ = _main_clients(mod, monkeypatch)

    # auto-detection probes with an opensearch client first
    probe = MagicMock()
    probe.__class__ = type("FakeOS", (), {"__module__": "opensearchpy.client"})
    probe.info.return_value = {"version": {"distribution": "opensearch", "number": "2.19.0"}}
    made = []
    monkeypatch.setattr(mod, "make_client", lambda url, st, **kw: made.append((url, st)) or probe)

    argv = [a for i, a in enumerate(_BASE_ARGV) if _BASE_ARGV[i - 1] != "--source-type" and a != "--source-type"]
    rc = mod.main(argv)
    assert rc == 0
    # probe (opensearch) -> source (opensearch, since probe detects os) -> target
    assert made == [("http://src", "opensearch"), ("http://src", "opensearch"), ("http://dst", "opensearch")]
    probe.close.assert_called_once()


def test_main_detect_es_source_via_probe(monkeypatch):
    """A probe that reports elasticsearch -> source client built as 'elasticsearch'."""
    mod = _migration_tool()
    _, _, _, _ = _main_clients(mod, monkeypatch)

    probe = MagicMock()
    probe.__class__ = type("FakeOS", (), {"__module__": "opensearchpy.client"})
    probe.info.return_value = {"version": {"number": "7.17.13"}}  # no distribution -> es
    made = []
    monkeypatch.setattr(mod, "make_client", lambda url, st, **kw: made.append((url, st)) or probe)

    argv = [a for i, a in enumerate(_BASE_ARGV) if _BASE_ARGV[i - 1] != "--source-type" and a != "--source-type"]
    rc = mod.main(argv)
    assert rc == 0
    assert made[1] == ("http://src", "elasticsearch")


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--engine", "lucene"),
        ("--engine", "faiss"),
        ("--engine", "nmslib"),
        ("--data-type", "float"),
        ("--data-type", "byte"),
        ("--source-type", "es"),
        ("--source-type", "os"),
    ],
)
def test_main_valid_choices_accepted(monkeypatch, flag, value):
    """Every declared choice must parse — a mutated choices list rejects it."""
    mod = _migration_tool()
    _main_clients(mod, monkeypatch)
    argv = [a for i, a in enumerate(_BASE_ARGV) if not (_BASE_ARGV[i - 1] == flag or a == flag)]
    rc = mod.main([*argv, flag, value])
    assert rc == 0


def test_main_explicit_source_type_auto(monkeypatch):
    """'auto' must stay a valid choice even though it's also the default."""
    mod = _migration_tool()
    _main_clients(mod, monkeypatch)
    probe = MagicMock()
    probe.__class__ = type("FakeOS", (), {"__module__": "opensearchpy.client"})
    probe.info.return_value = {"version": {"number": "7.17.13"}}
    monkeypatch.setattr(mod, "make_client", lambda url, st, **kw: probe)

    argv = [a for i, a in enumerate(_BASE_ARGV) if not (_BASE_ARGV[i - 1] == "--source-type" or a == "--source-type")]
    rc = mod.main([*argv, "--source-type", "auto"])
    assert rc == 0


def test_main_timeout_flows_to_all_clients(monkeypatch):
    """--timeout configures the source probe/client and target client."""
    mod = _migration_tool()
    source, target, _, _ = _main_clients(mod, monkeypatch)
    calls = []

    def make_client(url, server_type, timeout=30):
        calls.append((url, server_type, timeout))
        return source if server_type == "elasticsearch" else target

    monkeypatch.setattr(mod, "make_client", make_client)
    rc = mod.main([*_BASE_ARGV, "--timeout", "180"])
    assert rc == 0
    assert calls == [("http://src", "elasticsearch", 180), ("http://dst", "opensearch", 180)]


def test_verify_migration_accumulates_batches_and_uses_exact_scan_mget_args(monkeypatch):
    """Verification counts must accumulate across every mget batch."""
    mod = _migration_tool()
    source, target = _fake_clients()

    sources = {f"v{i}": {"signature": [0.0] * 4, "path": f"v{i}.jpg", "metadata": {"i": i}} for i in range(5)}
    hits = [{"_id": doc_id, "_source": doc} for doc_id, doc in sources.items()]
    hits.insert(2, {"_id": "invalid", "_source": {"signature": [0.0] * 3}})
    scan_calls = []

    def fake_scan(client, **kwargs):
        scan_calls.append((client, kwargs))
        return iter(hits)

    def fake_mget(index, body):
        docs = []
        for doc_id in body["ids"]:
            if doc_id in {"v1", "v4"}:
                docs.append({"_id": doc_id, "found": False})
            elif doc_id == "v2":
                docs.append({"_id": doc_id, "found": True, "_source": {"signature": [0.0] * 4}})
            else:
                docs.append({"_id": doc_id, "found": True, "_source": sources[doc_id]})
        return {"docs": docs}

    target.mget.side_effect = fake_mget
    monkeypatch.setattr(mod, "_helpers_for", lambda c: (fake_scan, lambda c, a: (len(a), [])))

    report = mod.verify_migration(source, target, "src", "dst", dimension=4, batch_size=2)

    assert report == {"valid": 5, "invalid": 1, "missing": 2, "bad": 1}
    assert scan_calls == [
        (
            source,
            {
                "index": "src",
                "query": {"query": {"match_all": {}}},
                "_source": True,
                "preserve_order": False,
            },
        )
    ]
    assert [call.kwargs for call in target.mget.call_args_list] == [
        {"index": "dst", "body": {"ids": ["v0", "v1"]}},
        {"index": "dst", "body": {"ids": ["v2", "v3"]}},
        {"index": "dst", "body": {"ids": ["v4"]}},
    ]


def test_migrate_skip_existing_accumulates_batches_and_uses_exact_mget_args(monkeypatch):
    """Resume-mode counters must accumulate intact documents across batches."""
    mod = _migration_tool()
    source, target = _fake_clients()

    sources = {f"v{i}": {"signature": [0.0] * 4, "path": f"v{i}.jpg", "metadata": {"i": i}} for i in range(5)}
    hits = [{"_id": doc_id, "_source": doc} for doc_id, doc in sources.items()]
    hits.append({"_id": "invalid", "_source": {"signature": [0.0] * 3}})

    def fake_mget(index, body):
        docs = []
        for doc_id in body["ids"]:
            if doc_id == "v1":
                docs.append({"_id": doc_id, "found": False})
            elif doc_id == "v2":
                docs.append({"_id": doc_id, "found": True, "_source": {"signature": [0.0] * 4}})
            elif doc_id == "v4":
                docs.append({"_id": doc_id, "error": {"type": "unavailable_shards_exception"}})
            else:
                docs.append({"_id": doc_id, "found": True, "_source": sources[doc_id]})
        return {"docs": docs}

    target.mget.side_effect = fake_mget
    bulked = []

    def fake_bulk(client, actions):
        bulked.append([a["_id"] for a in actions])
        return len(actions), []

    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter(hits), fake_bulk))
    stats = mod.migrate_index(source, target, "src", "dst", dimension=4, batch_size=2, skip_existing=True)

    assert stats == {"scanned": 6, "indexed": 3, "skipped": 3, "invalid": 1, "already_existing": 2}
    assert [call.kwargs for call in target.mget.call_args_list] == [
        {"index": "dst", "body": {"ids": ["v0", "v1"]}},
        {"index": "dst", "body": {"ids": ["v2", "v3"]}},
        {"index": "dst", "body": {"ids": ["v4"]}},
    ]
    assert bulked == [["v1"], ["v2"], ["v4"]]


def test_main_delete_source_verifies_exact_target_before_delete(monkeypatch):
    """Destructive cleanup verification receives the concrete clients and indexes."""
    mod = _migration_tool()
    source, target, _, _ = _main_clients(mod, monkeypatch)
    calls = []

    monkeypatch.setattr(
        mod,
        "migrate_index",
        lambda *a, **kw: {"scanned": 0, "indexed": 0, "skipped": 0, "invalid": 0, "already_existing": 0},
    )

    def fake_verify_migration(*args):
        calls.append(args)
        return {"valid": 0, "invalid": 0, "missing": 0, "bad": 0}

    monkeypatch.setattr(mod, "verify_migration", fake_verify_migration)
    assert mod.main([*_BASE_ARGV, "--delete-source"]) == 0
    assert calls == [(source, target, "s", "d", 648)]
    source.indices.delete.assert_called_once_with(index="s")


@pytest.mark.parametrize(
    "report",
    [
        {"valid": 1, "invalid": 1, "missing": 0, "bad": 0},
        {"valid": 1, "invalid": 0, "missing": 1, "bad": 0},
        {"valid": 1, "invalid": 0, "missing": 0, "bad": 1},
    ],
)
def test_main_delete_source_refuses_incomplete_target_copy(monkeypatch, report):
    """Any invalid, missing, or corrupted target document blocks deletion."""
    mod = _migration_tool()
    source, _target, _, _ = _main_clients(mod, monkeypatch)
    monkeypatch.setattr(
        mod,
        "migrate_index",
        lambda *a, **kw: {"scanned": 1, "indexed": 1, "skipped": 0, "invalid": 0, "already_existing": 0},
    )
    monkeypatch.setattr(mod, "verify_migration", lambda *a, **kw: report)

    assert mod.main([*_BASE_ARGV, "--delete-source"]) == 1
    source.indices.delete.assert_not_called()


def test_main_accounting_includes_invalid_and_already_existing(monkeypatch):
    """All terminal document categories count toward scanned-document accounting."""
    mod = _migration_tool()
    _source, _target, _, verify_calls = _main_clients(mod, monkeypatch)
    monkeypatch.setattr(
        mod,
        "migrate_index",
        lambda *a, **kw: {"scanned": 3, "indexed": 1, "skipped": 2, "invalid": 1, "already_existing": 1},
    )

    assert mod.main(_BASE_ARGV) == 0
    assert len(verify_calls) == 1


def test_main_rejects_unaccounted_documents_before_verification(monkeypatch):
    """A mismatch between scanned and terminal document counts is an error."""
    mod = _migration_tool()
    _source, _target, _, verify_calls = _main_clients(mod, monkeypatch)
    monkeypatch.setattr(
        mod,
        "migrate_index",
        lambda *a, **kw: {"scanned": 2, "indexed": 1, "skipped": 0, "invalid": 0, "already_existing": 0},
    )

    assert mod.main(_BASE_ARGV) == 1
    assert verify_calls == []


@pytest.mark.parametrize("pattern", ["images*", "images?", "images,other", ""])
def test_migrate_index_rejects_source_index_patterns(monkeypatch, pattern):
    """Source index expressions must not expand beyond one named index or alias."""
    mod = _migration_tool()
    source, target = _fake_clients()
    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter([]), lambda c, a: (0, [])))

    with pytest.raises(ValueError, match="source index must be a single concrete index or alias"):
        mod.migrate_index(source, target, pattern, "dst", dimension=4)


@pytest.mark.parametrize("pattern", ["images*", "images?", "images,other", ""])
def test_migrate_index_rejects_target_index_patterns(monkeypatch, pattern):
    """Target index expressions must not expand beyond one named index or alias."""
    mod = _migration_tool()
    source, target = _fake_clients()
    monkeypatch.setattr(mod, "_helpers_for", lambda c: (lambda *a, **k: iter([]), lambda c, a: (0, [])))

    with pytest.raises(ValueError, match="target index must be a single concrete index or alias"):
        mod.migrate_index(source, target, "src", pattern, dimension=4)
    target.indices.create.assert_not_called()


def test_migration_make_client_applies_timeout_to_pinned_clients():
    """Client construction must put --timeout on the transport, not in ignored kwargs."""
    mod = _migration_tool()

    es = mod.make_client("http://localhost:9200", "elasticsearch", timeout=37)
    assert type(es).__module__.startswith("elasticsearch")
    assert es.transport.connection_pool.connections[0].timeout == 37
    assert es.transport.connection_pool.connections[0].port == 9200
    assert es.transport.retry_on_timeout is True
    assert es.transport.max_retries == 3

    os_client = mod.make_client("http://localhost:9201", "opensearch", timeout=38)
    assert type(os_client).__module__.startswith("opensearchpy")
    assert os_client.transport.connection_pool.connections[0].timeout == 38
    assert os_client.transport.connection_pool.connections[0].port == 9201
    assert os_client.transport.retry_on_timeout is True
    assert os_client.transport.max_retries == 3
