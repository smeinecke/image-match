"""Integration tests for tools/migrate_to_knn.py.

Covers Elasticsearch -> OpenSearch and OpenSearch -> OpenSearch migration
into a hybrid k-NN index, then verifies both the classic word driver and the
new knn driver can search the migrated index.
"""

import os
from contextlib import suppress

import pytest
import tools.migrate_to_knn as migrate_tool

from .helpers import MAPPINGS, OPENSEARCH_URLS, make_backend, random_index_name, wait_until_ready

pytestmark = pytest.mark.integration

DIMENSION = 648


@pytest.fixture
def os_backend():
    return make_backend("opensearch")


@pytest.fixture
def os3_backend():
    return make_backend("opensearch3")


@pytest.fixture
def es_backend():
    return make_backend("elasticsearch")


def _seed_word_index(backend, images=("test1.jpg", "test2.jpg")):
    """Create a word-overlap index on `backend` with `images` indexed."""
    name = random_index_name("test_mig_src")
    backend.client.indices.create(index=name, body=MAPPINGS)
    driver = backend.driver(backend.client, index=name)
    for img in images:
        driver.add_image(img, refresh_after=True)
    return name


def _teardown(client, name, exc):
    with suppress(exc.NotFoundError):
        client.indices.delete(index=name)


def test_detect_server_type(es_backend, os_backend, os3_backend):
    wait_until_ready(es_backend.client, "elasticsearch")
    wait_until_ready(os_backend.client, "opensearch")
    wait_until_ready(os3_backend.client, "opensearch3")
    assert migrate_tool.detect_server_type(es_backend.client) == "elasticsearch"
    assert migrate_tool.detect_server_type(os_backend.client) == "opensearch"
    assert migrate_tool.detect_server_type(os3_backend.client) == "opensearch"
    # version detection: OS2 cluster reports major 2, OS3 reports 3
    assert migrate_tool.detect_server(os_backend.client) == ("opensearch", 2)
    assert migrate_tool.detect_server(os3_backend.client) == ("opensearch", 3)


def test_migrate_es_to_os_knn(es_backend, os_backend, requires_download):
    """Full ES -> OS k-NN migration: old and new drivers both work after."""
    wait_until_ready(es_backend.client, "elasticsearch")
    wait_until_ready(os_backend.client, "opensearch")

    src = _seed_word_index(es_backend)
    dst = random_index_name("test_mig_dst")

    try:
        stats = migrate_tool.migrate_index(es_backend.client, os_backend.client, src, dst, dimension=DIMENSION)
        assert stats["scanned"] == 2
        assert stats["indexed"] == 2
        assert stats["skipped"] == 0
        assert migrate_tool.verify_index(os_backend.client, dst, DIMENSION)

        os_backend.client.indices.refresh(index=dst)

        # the new knn driver finds the golden match on the migrated index
        from image_match.opensearch_knn_driver import SignatureOpenSearchKNN

        knn_driver = SignatureOpenSearchKNN(os_backend.client, index=dst)
        r = knn_driver.search_image("test1.jpg")
        assert r[0]["path"] == "test1.jpg"
        assert r[0]["dist"] == 0.0
        assert r[-1]["dist"] == 0.42412912927363733

        # and the classic word driver still works on the hybrid index (rollback)
        word_driver = os_backend.driver(os_backend.client, index=dst)
        r = word_driver.search_image("test1.jpg")
        assert r[0]["path"] == "test1.jpg"
        assert r[0]["dist"] == 0.0
    finally:
        _teardown(es_backend.client, src, es_backend.exc)
        _teardown(os_backend.client, dst, os_backend.exc)


def test_migrate_os_to_os_knn(os_backend, requires_download):
    wait_until_ready(os_backend.client, "opensearch")

    src = _seed_word_index(os_backend)
    dst = random_index_name("test_mig_dst")

    try:
        stats = migrate_tool.migrate_index(os_backend.client, os_backend.client, src, dst, dimension=DIMENSION, data_type="byte")
        assert stats["indexed"] == 2
        mapping = os_backend.client.indices.get_mapping(index=dst)
        signature_mapping = mapping[dst]["mappings"]["properties"]["signature"]
        assert signature_mapping["data_type"].lower() == "byte"

        os_backend.client.indices.refresh(index=dst)

        from image_match.opensearch_knn_driver import SignatureOpenSearchKNN

        r = SignatureOpenSearchKNN(os_backend.client, index=dst).search_image("test1.jpg")
        assert r[0]["path"] == "test1.jpg"
        assert r[0]["dist"] == 0.0
    finally:
        _teardown(os_backend.client, src, os_backend.exc)
        _teardown(os_backend.client, dst, os_backend.exc)


def test_migrate_skips_bad_dimensions(os_backend, requires_download):
    """Docs whose signature doesn't match --dimension are skipped, not fatal."""
    wait_until_ready(os_backend.client, "opensearch")

    src = _seed_word_index(os_backend, images=("test1.jpg",))
    dst = random_index_name("test_mig_dst")

    try:
        stats = migrate_tool.migrate_index(os_backend.client, os_backend.client, src, dst, dimension=64)
        assert stats["scanned"] == 1
        assert stats["indexed"] == 0
        assert stats["skipped"] == 1
    finally:
        _teardown(os_backend.client, src, os_backend.exc)
        _teardown(os_backend.client, dst, os_backend.exc)


def test_migrate_os2_to_os3_knn(os_backend, os3_backend, requires_download):
    """OS2 word index -> OS3 knn index; knn driver finds the golden match."""
    wait_until_ready(os_backend.client, "opensearch")
    wait_until_ready(os3_backend.client, "opensearch3")

    src = _seed_word_index(os_backend)
    dst = random_index_name("test_mig_os3")

    try:
        stats = migrate_tool.migrate_index(os_backend.client, os3_backend.client, src, dst, dimension=DIMENSION)
        assert stats["indexed"] == 2
        assert migrate_tool.verify_index(os3_backend.client, dst, DIMENSION)

        os3_backend.client.indices.refresh(index=dst)

        from image_match.opensearch_knn_driver import SignatureOpenSearchKNN

        r = SignatureOpenSearchKNN(os3_backend.client, index=dst).search_image("test1.jpg")
        assert r[0]["path"] == "test1.jpg"
        assert r[0]["dist"] == 0.0
        assert r[-1]["dist"] == 0.42412912927363733
    finally:
        _teardown(os_backend.client, src, os_backend.exc)
        _teardown(os3_backend.client, dst, os3_backend.exc)


def test_migrate_rejects_plain_existing_target(os_backend):
    """An existing non-kNN target is rejected before documents can be appended."""
    wait_until_ready(os_backend.client, "opensearch")
    src = random_index_name("test_mig_plain_src")
    dst = random_index_name("test_mig_plain_dst")
    os_backend.client.indices.create(index=src, body=MAPPINGS)
    os_backend.client.indices.create(index=dst)
    try:
        with pytest.raises(ValueError, match="knn_vector"):
            migrate_tool.migrate_index(os_backend.client, os_backend.client, src, dst, dimension=DIMENSION)
    finally:
        _teardown(os_backend.client, src, os_backend.exc)
        _teardown(os_backend.client, dst, os_backend.exc)


def test_migrate_rejects_multi_index_source_alias(os_backend):
    """A multi-index source alias cannot be migrated as if it were one index."""
    wait_until_ready(os_backend.client, "opensearch")
    src_a = random_index_name("test_mig_alias_src_a")
    src_b = random_index_name("test_mig_alias_src_b")
    alias = random_index_name("test_mig_multi_alias")
    dst = random_index_name("test_mig_multi_dst")
    os_backend.client.indices.create(index=src_a, body=MAPPINGS)
    os_backend.client.indices.create(index=src_b, body=MAPPINGS)
    os_backend.client.indices.put_alias(index=f"{src_a},{src_b}", name=alias)
    try:
        with pytest.raises(ValueError, match="exactly one"):
            migrate_tool.migrate_index(os_backend.client, os_backend.client, alias, dst, dimension=DIMENSION)
        assert not os_backend.client.indices.exists(index=dst)
    finally:
        _teardown(os_backend.client, src_a, os_backend.exc)
        _teardown(os_backend.client, src_b, os_backend.exc)
        _teardown(os_backend.client, dst, os_backend.exc)


def test_migrate_rejects_alias_to_same_physical_index(os_backend):
    """A target alias for the source index must not bypass same-index protection."""
    wait_until_ready(os_backend.client, "opensearch")
    from image_match.opensearch_knn_driver import knn_index_body

    src = random_index_name("test_mig_alias_src")
    alias = random_index_name("test_mig_alias_dst")
    os_backend.client.indices.create(index=src, body=knn_index_body(DIMENSION))
    os_backend.client.indices.put_alias(index=src, name=alias)
    try:
        with pytest.raises(ValueError, match="same index"):
            migrate_tool.migrate_index(os_backend.client, os_backend.client, src, alias, dimension=DIMENSION)
    finally:
        _teardown(os_backend.client, src, os_backend.exc)


def test_migrate_nmslib_rejected_on_os3(os_backend, os3_backend, requires_download):
    """nmslib is blocked for new indexes on OpenSearch 3 — fail fast."""
    wait_until_ready(os_backend.client, "opensearch")
    wait_until_ready(os3_backend.client, "opensearch3")

    src = _seed_word_index(os_backend, images=("test1.jpg",))
    dst = random_index_name("test_mig_os3")

    try:
        with pytest.raises(ValueError, match="nmslib"):
            migrate_tool.migrate_index(os_backend.client, os3_backend.client, src, dst, dimension=DIMENSION, engine="nmslib")
        # the target index must not have been created
        assert not os3_backend.client.indices.exists(index=dst)
    finally:
        _teardown(os_backend.client, src, os_backend.exc)
        _teardown(os3_backend.client, dst, os3_backend.exc)


def test_migrate_rerun_is_idempotent(os_backend, requires_download):
    """Preserving _id means a second run overwrites rather than duplicates."""
    wait_until_ready(os_backend.client, "opensearch")

    src = _seed_word_index(os_backend, images=("test1.jpg",))
    dst = random_index_name("test_mig_dst")

    try:
        migrate_tool.migrate_index(os_backend.client, os_backend.client, src, dst, dimension=DIMENSION)
        stats = migrate_tool.migrate_index(os_backend.client, os_backend.client, src, dst, dimension=DIMENSION)
        assert stats["indexed"] == 1
        os_backend.client.indices.refresh(index=dst)
        assert os_backend.client.count(index=dst)["count"] == 1
    finally:
        _teardown(os_backend.client, src, os_backend.exc)
        _teardown(os_backend.client, dst, os_backend.exc)


def test_verify_migration_detects_incomplete_target_document(os_backend, requires_download):
    """Destructive-cleanup verification must compare document content, not only id/signature shape."""
    wait_until_ready(os_backend.client, "opensearch")
    from image_match.opensearch_knn_driver import knn_index_body

    src = random_index_name("test_mig_verify_src")
    dst = random_index_name("test_mig_verify_dst")
    os_backend.client.indices.create(index=src, body=MAPPINGS)
    os_backend.client.indices.create(index=dst, body=knn_index_body(DIMENSION))
    try:
        driver = os_backend.driver(os_backend.client, index=src)
        driver.add_image("test1.jpg", metadata={"tenant_id": "foo"}, refresh_after=True)
        hit = os_backend.client.search(index=src, body={"query": {"match_all": {}}})["hits"]["hits"][0]

        # Same id and valid signature, but not the complete source document.
        os_backend.client.index(
            index=dst,
            id=hit["_id"],
            body={"signature": hit["_source"]["signature"], "path": "test1.jpg"},
            refresh=True,
        )

        report = migrate_tool.verify_migration(os_backend.client, os_backend.client, src, dst, DIMENSION)
        assert report["bad"] == 1
    finally:
        _teardown(os_backend.client, src, os_backend.exc)
        _teardown(os_backend.client, dst, os_backend.exc)


def test_migrate_skip_existing_reindexes_mismatched_target_document(os_backend, requires_download):
    """Resume mode must skip only intact migrated documents, not unrelated id collisions."""
    wait_until_ready(os_backend.client, "opensearch")
    from image_match.opensearch_knn_driver import knn_index_body

    src = random_index_name("test_mig_collision_src")
    dst = random_index_name("test_mig_collision_dst")
    os_backend.client.indices.create(index=src, body=MAPPINGS)
    os_backend.client.indices.create(index=dst, body=knn_index_body(DIMENSION))
    try:
        driver = os_backend.driver(os_backend.client, index=src)
        driver.add_image("test1.jpg", metadata={"tenant_id": "foo"}, refresh_after=True)
        hit = os_backend.client.search(index=src, body={"query": {"match_all": {}}})["hits"]["hits"][0]

        # Same id and valid signature, but missing words/metadata. Resume mode
        # must overwrite this with the complete source document.
        os_backend.client.index(
            index=dst,
            id=hit["_id"],
            body={"signature": hit["_source"]["signature"], "path": "test1.jpg"},
            refresh=True,
        )

        stats = migrate_tool.migrate_index(os_backend.client, os_backend.client, src, dst, dimension=DIMENSION, skip_existing=True)
        assert stats == {"scanned": 1, "indexed": 1, "skipped": 0, "invalid": 0, "already_existing": 0}

        target_doc = os_backend.client.get(index=dst, id=hit["_id"])["_source"]
        assert target_doc == hit["_source"]
    finally:
        _teardown(os_backend.client, src, os_backend.exc)
        _teardown(os_backend.client, dst, os_backend.exc)


def test_migrate_skip_existing_and_cli_delete_source(os_backend, requires_download):
    """Resume mode skips migrated ids; the CLI deletes the source only after verification."""
    wait_until_ready(os_backend.client, "opensearch")

    src = _seed_word_index(os_backend, images=("test1.jpg",))
    dst = random_index_name("test_mig_dst")

    try:
        stats = migrate_tool.migrate_index(os_backend.client, os_backend.client, src, dst, dimension=DIMENSION)
        assert stats["indexed"] == 1

        driver = os_backend.driver(os_backend.client, index=src)
        driver.add_image("test2.jpg", refresh_after=True)

        stats = migrate_tool.migrate_index(os_backend.client, os_backend.client, src, dst, dimension=DIMENSION, skip_existing=True)
        assert stats == {"scanned": 2, "indexed": 1, "skipped": 1, "invalid": 0, "already_existing": 1}

        env_var, default_url = OPENSEARCH_URLS["opensearch"]
        url = os.environ.get(env_var, default_url)
        rc = migrate_tool.main([
            "--source-url",
            url,
            "--source-index",
            src,
            "--target-url",
            url,
            "--target-index",
            dst,
            "--skip-existing",
            "--delete-source",
        ])
        assert rc == 0
        assert not os_backend.client.indices.exists(index=src)
        assert os_backend.client.count(index=dst)["count"] == 2
    finally:
        _teardown(os_backend.client, src, os_backend.exc)
        _teardown(os_backend.client, dst, os_backend.exc)


def test_migrate_sliced(os_backend, requires_download):
    """slices > 1 fans the scan out into parallel sliced scrolls — every doc lands exactly once."""
    wait_until_ready(os_backend.client, "opensearch")

    src = _seed_word_index(os_backend)
    dst = random_index_name("test_mig_dst")

    try:
        stats = migrate_tool.migrate_index(os_backend.client, os_backend.client, src, dst, dimension=DIMENSION, slices=2)
        assert stats["scanned"] == 2
        assert stats["indexed"] == 2
        assert stats["skipped"] == 0
        assert migrate_tool.verify_index(os_backend.client, dst, DIMENSION)
    finally:
        _teardown(os_backend.client, src, os_backend.exc)
        _teardown(os_backend.client, dst, os_backend.exc)


def test_migrate_rejects_faiss_cosinesimil_on_os3(os_backend, os3_backend, requires_download):
    """faiss/cosinesimil rewrites _source on OS3 and cannot be rescored correctly."""
    wait_until_ready(os_backend.client, "opensearch")
    wait_until_ready(os3_backend.client, "opensearch3")

    src = _seed_word_index(os_backend, images=("test1.jpg",))
    dst = random_index_name("test_mig_os3")

    try:
        with pytest.raises(ValueError, match="cosinesimil"):
            migrate_tool.migrate_index(os_backend.client, os3_backend.client, src, dst, dimension=DIMENSION, engine="faiss", space_type="cosinesimil")
        assert not os3_backend.client.indices.exists(index=dst)
    finally:
        _teardown(os_backend.client, src, os_backend.exc)
        _teardown(os3_backend.client, dst, os3_backend.exc)


def test_migrate_rejects_existing_faiss_cosinesimil_target_on_os3(os_backend, os3_backend):
    """The guard also applies when appending into a pre-created target index."""
    wait_until_ready(os3_backend.client, "opensearch3")
    from image_match.opensearch_knn_driver import knn_index_body

    dst = random_index_name("test_mig_os3_existing")
    src = random_index_name("test_mig_os3_plain_src")
    os_backend.client.indices.create(index=src, body=MAPPINGS)
    os3_backend.client.indices.create(index=dst, body=knn_index_body(DIMENSION, engine="faiss", space_type="cosinesimil"))
    try:
        with pytest.raises(ValueError, match="cosinesimil"):
            migrate_tool.migrate_index(os_backend.client, os3_backend.client, src, dst, dimension=DIMENSION)
    finally:
        _teardown(os_backend.client, src, os_backend.exc)
        _teardown(os3_backend.client, dst, os3_backend.exc)


@pytest.mark.parametrize("backend_name", ["opensearch", "opensearch3"])
def test_migrate_custom_engine_space_and_data_type(backend_name, requires_download):
    """Engine, space type, data type, and small batch sizes work end to end."""
    backend = make_backend(backend_name)
    wait_until_ready(backend.client, backend_name)

    src = _seed_word_index(backend)
    targets = []
    try:
        for engine, space_type, data_type in (("faiss", "l2", "byte"), ("lucene", "cosinesimil", "float")):
            dst = random_index_name("test_mig_custom")
            targets.append(dst)
            stats = migrate_tool.migrate_index(
                backend.client,
                backend.client,
                src,
                dst,
                dimension=DIMENSION,
                engine=engine,
                space_type=space_type,
                data_type=data_type,
                batch_size=1,
            )
            assert stats == {"scanned": 2, "indexed": 2, "skipped": 0, "invalid": 0, "already_existing": 0}

            mapping = backend.client.indices.get_mapping(index=dst)
            signature_mapping = mapping[dst]["mappings"]["properties"]["signature"]
            assert signature_mapping.get("data_type", "float").lower() == data_type
            assert signature_mapping["method"]["engine"] == engine
            assert signature_mapping["method"]["space_type"] == space_type

            from image_match.opensearch_knn_driver import SignatureOpenSearchKNN

            r = SignatureOpenSearchKNN(backend.client, index=dst).search_image("test1.jpg")
            assert r[0]["path"] == "test1.jpg"
            assert r[0]["dist"] == 0.0
    finally:
        _teardown(backend.client, src, backend.exc)
        for dst in targets:
            _teardown(backend.client, dst, backend.exc)


@pytest.mark.parametrize("backend_name", ["opensearch", "opensearch3"])
def test_migrate_custom_signature_dimension(backend_name, requires_download):
    """--dimension is not hardcoded to the default 648-length signature."""
    backend = make_backend(backend_name)
    wait_until_ready(backend.client, backend_name)

    src = random_index_name("test_mig_dim_src")
    dst = random_index_name("test_mig_dim_dst")
    dimension = 5 * 5 * 8  # n_grid=5 with diagonal neighbors
    backend.client.indices.create(index=src, body=MAPPINGS)
    try:
        driver = backend.driver(backend.client, index=src, n_grid=5)
        driver.add_image("test1.jpg", refresh_after=True)

        stats = migrate_tool.migrate_index(backend.client, backend.client, src, dst, dimension=dimension)
        assert stats == {"scanned": 1, "indexed": 1, "skipped": 0, "invalid": 0, "already_existing": 0}

        mapping = backend.client.indices.get_mapping(index=dst)
        assert mapping[dst]["mappings"]["properties"]["signature"]["dimension"] == dimension

        from image_match.opensearch_knn_driver import SignatureOpenSearchKNN

        r = SignatureOpenSearchKNN(backend.client, index=dst, n_grid=5).search_image("test1.jpg")
        assert r[0]["path"] == "test1.jpg"
        assert r[0]["dist"] == 0.0
    finally:
        _teardown(backend.client, src, backend.exc)
        _teardown(backend.client, dst, backend.exc)
