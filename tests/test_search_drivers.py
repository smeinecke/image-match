from contextlib import suppress
from time import sleep

import pytest
from PIL import Image

from .helpers import MAPPINGS, TEST_IMG_URL, random_index_name, wait_until_ready

pytestmark = pytest.mark.integration


@pytest.fixture
def index_name(backend):
    """A fresh, uniquely-named index per test."""
    name = random_index_name()
    backend.client.indices.create(index=name, body=MAPPINGS)
    yield name
    with suppress(backend.exc.NotFoundError):
        backend.client.indices.delete(index=name)


@pytest.fixture
def ses(backend, index_name, requires_download):
    return backend.driver(backend.client, index=index_name)


def test_backend_running(backend):
    wait_until_ready(backend.client, backend.name)


def test_add_image_by_url(ses):
    ses.add_image(TEST_IMG_URL)
    ses.add_image(TEST_IMG_URL)
    assert True


def test_add_image_by_path(ses):
    ses.add_image("test1.jpg")
    assert True


def test_index_refresh(ses):
    ses.add_image("test1.jpg", refresh_after=True)
    r = ses.search_image("test1.jpg")
    assert len(r) == 1


def test_add_image_pathlike(ses):
    """PathLike inputs are stored under their normalized string path."""
    from pathlib import Path

    ses.add_image(Path("test1.jpg"), refresh_after=True)
    r = ses.search_image("test1.jpg")
    assert len(r) == 1
    assert r[0]["path"] == "test1.jpg"


def test_add_image_as_bytestream(ses):
    with open("test1.jpg", "rb") as f:
        ses.add_image("bytestream_test", img=f.read(), bytestream=True)
    assert True


def test_add_image_with_different_name(ses):
    ses.add_image("custom_name_test", img="test1.jpg", bytestream=False)
    assert True


def test_lookup_from_url(ses):
    ses.add_image("test1.jpg", refresh_after=True)
    r = ses.search_image(TEST_IMG_URL)
    assert len(r) == 1
    assert r[0]["path"] == "test1.jpg"
    assert "score" in r[0]
    assert "dist" in r[0]
    assert "id" in r[0]


def test_lookup_from_file(ses):
    ses.add_image("test1.jpg", refresh_after=True)
    r = ses.search_image("test1.jpg")
    assert len(r) == 1
    assert r[0]["path"] == "test1.jpg"
    assert "score" in r[0]
    assert "dist" in r[0]
    assert "id" in r[0]


def test_lookup_from_bytestream(ses):
    ses.add_image("test1.jpg", refresh_after=True)
    with open("test1.jpg", "rb") as f:
        r = ses.search_image(f.read(), bytestream=True)
    assert len(r) == 1
    assert r[0]["path"] == "test1.jpg"
    assert "score" in r[0]
    assert "dist" in r[0]
    assert "id" in r[0]


def test_lookup_with_cutoff(ses):
    ses.add_image("test2.jpg", refresh_after=True)
    ses.distance_cutoff = 0.01
    r = ses.search_image("test1.jpg")
    assert len(r) == 0


def test_distance_consistency(ses):
    ses.add_image("test1.jpg")
    ses.add_image("test2.jpg", refresh_after=True)
    r = ses.search_image("test1.jpg")
    assert r[0]["dist"] == 0.0
    assert r[-1]["dist"] == 0.42412912927363733


def test_add_image_with_metadata(ses):
    metadata = {"some_info": {"test": "ok!"}}
    ses.add_image("test1.jpg", metadata=metadata, refresh_after=True)
    r = ses.search_image("test1.jpg")
    assert r[0]["metadata"] == metadata
    assert "path" in r[0]
    assert "score" in r[0]
    assert "dist" in r[0]
    assert "id" in r[0]


def test_lookup_with_filter_by_metadata(ses):
    metadata = {"tenant_id": "foo"}
    ses.add_image("test1.jpg", metadata=metadata, refresh_after=True)

    metadata2 = {"tenant_id": "bar-2"}
    ses.add_image("test2.jpg", metadata=metadata2, refresh_after=True)

    r = ses.search_image("test1.jpg", pre_filter={"term": {"metadata.tenant_id": "foo"}})
    assert len(r) == 1
    assert r[0]["metadata"] == metadata

    r = ses.search_image("test1.jpg", pre_filter={"term": {"metadata.tenant_id": "bar-2"}})
    assert len(r) == 1
    assert r[0]["metadata"] == metadata2

    r = ses.search_image("test1.jpg", pre_filter={"term": {"metadata.tenant_id": "bar-3"}})
    assert len(r) == 0


def test_all_orientations(ses):
    import numpy as np
    from PIL import ImageOps

    im = Image.open("test1.jpg")
    im.rotate(90, expand=True).save("rotated_test1.jpg")

    ses.add_image("test1.jpg", refresh_after=True)
    r = ses.search_image("rotated_test1.jpg", all_orientations=True, n_threads=2)
    assert len(r) == 1
    assert r[0]["path"] == "test1.jpg"
    assert r[0]["dist"] < 0.1  # some error from rotation

    with open("rotated_test1.jpg", "rb") as f:
        r = ses.search_image(f.read(), bytestream=True, all_orientations=True)
        assert len(r) == 1
        assert r[0]["dist"] < 0.1  # some error from rotation

    # Mirrors and color inversions are advertised all_orientations modes too.
    # Passing arrays avoids JPEG recompression noise, so the inverse transform
    # should reproduce the stored signature almost exactly.
    for transformed in (np.array(ImageOps.mirror(im)), np.array(ImageOps.invert(im.convert("RGB")))):
        r = ses.search_image(transformed, all_orientations=True)
        assert len(r) == 1
        assert r[0]["path"] == "test1.jpg"
        assert r[0]["dist"] < 0.05


def test_duplicate(ses):
    ses.add_image("test1.jpg", refresh_after=True)
    ses.add_image("test1.jpg", refresh_after=True)
    r = ses.search_image("test1.jpg")
    assert len(r) == 2
    assert r[0]["path"] == "test1.jpg"
    assert "score" in r[0]
    assert "dist" in r[0]
    assert "id" in r[0]


def test_duplicate_removal(ses):
    for i in range(10):
        ses.add_image("test1.jpg", refresh_after=(i == 9))
    r = ses.search_image("test1.jpg")
    assert len(r) == 10
    ses.delete_duplicates("test1.jpg")
    sleep(1)
    r = ses.search_image("test1.jpg")
    assert len(r) == 1


def test_duplicate_removal_with_limit(ses):
    for i in range(10):
        ses.add_image("test1.jpg", refresh_after=(i == 9))
    # scan cap of 3 -> only 2 deletes happen, 8 remain
    ses.delete_duplicates("test1.jpg", limit=3)
    sleep(1)
    r = ses.search_image("test1.jpg")
    assert len(r) == 8


def test_add_images_bulk_and_delete_image(ses):
    """Bulk-insert several images, search, then remove one entirely."""
    n = ses.add_images(["test1.jpg", "test2.jpg", "test_diff.jpg"], metadata={"batch": "bulk"}, n_threads=2, chunk_size=2, refresh_after=True)
    assert n == 3

    r = ses.search_image("test1.jpg")
    # test_diff is a near-duplicate of test1, test2 is just under the cutoff
    assert len(r) == 3
    assert all(hit["metadata"]["batch"] == "bulk" for hit in r)

    assert ses.delete_image("test_diff.jpg") == 1
    sleep(1)
    # remix is close enough to match the Mona Lisas - only its own record is gone
    r = ses.search_image("test_diff.jpg")
    assert all(hit["path"] != "test_diff.jpg" for hit in r)

    # delete_image removes *all* copies of a path (test1 now exists twice)
    ses.add_image("test1.jpg", refresh_after=True)
    assert ses.delete_image("test1.jpg") == 2
    sleep(1)
    r = ses.search_image("test1.jpg")
    assert [hit["path"] for hit in r] == ["test2.jpg"]


def test_constructor_cutoff_and_size(backend, index_name, requires_download):
    """Constructor-level cutoff and candidate-size options work end to end."""
    strict = backend.driver(backend.client, index=index_name, distance_cutoff=0.01)
    strict.add_image("test2.jpg", refresh_after=True)
    assert strict.search_image("test1.jpg") == []

    limited = backend.driver(backend.client, index=index_name, size=1)
    limited.add_image("test1.jpg")
    limited.add_image("test_diff.jpg", refresh_after=True)
    limited_hits = limited.search_image("test1.jpg")
    assert len(limited_hits) == 1
    assert limited_hits[0]["path"] == "test1.jpg"


def test_insert_records_accepts_pregenerated_records(ses):
    """The documented process-pool handoff inserts valid records end to end."""
    from image_match.signature_database_base import make_record

    rec = make_record("external_test1", ses.gis, ses.k, ses.N, img="test1.jpg")
    assert ses.insert_records([rec], refresh_after=True) == 1
    r = ses.search_image("test1.jpg")
    assert any(hit["path"] == "external_test1" and hit["dist"] == 0.0 for hit in r)


def test_pre_filter_list(ses):
    """pre_filter accepts a list of clauses (bool/filter list semantics)."""
    ses.add_image("test1.jpg", metadata={"tenant_id": "foo"}, refresh_after=True)
    ses.add_image("test2.jpg", metadata={"tenant_id": "bar"}, refresh_after=True)
    r = ses.search_image("test1.jpg", pre_filter=[{"term": {"metadata.tenant_id": "foo"}}])
    assert len(r) == 1
    assert r[0]["metadata"]["tenant_id"] == "foo"


def test_word_query_filter_and_minimum_should_match_semantics(backend, index_name):
    """Word clauses stay mandatory with filters, and minimum_should_match is honored."""
    signature = [1, 0] * 324
    query_words = [101, 102, 103, 104]

    def record(path, words):
        rec = {
            "path": path,
            "signature": list(signature),
            "metadata": {"tenant_id": "wanted"},
        }
        rec.update({f"simple_word_{i}": word for i, word in enumerate(words)})
        return rec

    query = record("query", query_words)
    docs = [
        record("two-overlaps", query_words[:2]),
        record("one-overlap", query_words[:1]),
        record("no-overlap", [999]),
    ]
    driver = backend.driver(backend.client, index=index_name)
    for rec in docs:
        driver.insert_single_record(rec)
    backend.client.indices.refresh(index=index_name)

    pre_filter = {"term": {"metadata.tenant_id": "wanted"}}

    def paths_for(driver):
        return {hit["path"] for hit in driver.search_single_record(dict(query), pre_filter=pre_filter)}

    for use_filter_context in (False, True):
        default_driver = backend.driver(backend.client, index=index_name, use_filter_context=use_filter_context)
        assert paths_for(default_driver) == {"two-overlaps", "one-overlap"}

        tuned_driver = backend.driver(
            backend.client,
            index=index_name,
            minimum_should_match=2,
            use_filter_context=use_filter_context,
        )
        assert paths_for(tuned_driver) == {"two-overlaps"}


def test_nonexistent_index_propagates(backend, requires_download):
    """Fault injection against the real server: querying an index that does
    not exist must surface a NotFoundError, not silently return []."""
    driver = backend.driver(backend.client, index=random_index_name("no_such_index"))
    with pytest.raises(backend.exc.NotFoundError):
        driver.search_image("test1.jpg")


def test_add_images_bytestream_inputs_and_aliases(ses):
    """Bulk raw bytes are searchable both without and with explicit identifiers."""
    import hashlib

    with open("test1.jpg", "rb") as f:
        data1 = f.read()
    with open("test2.jpg", "rb") as f:
        data2 = f.read()

    assert ses.add_images([data1, data2], bytestream=True, refresh_after=True) == 2
    expected = "sha256:" + hashlib.sha256(data1).hexdigest()
    r = ses.search_image(data1, bytestream=True)
    assert any(hit["path"] == expected and hit["dist"] == 0.0 for hit in r)

    assert ses.add_images(["bulk-bytes-alias"], imgs=[data1], bytestream=True, refresh_after=True) == 1
    r = ses.search_image(data1, bytestream=True)
    assert any(hit["path"] == "bulk-bytes-alias" and hit["dist"] == 0.0 for hit in r)

    from image_match.goldberg import ImageSignature

    arr = ImageSignature.preprocess_image("test1.jpg")
    assert ses.add_images([arr], refresh_after=True) == 1
    r = ses.search_image(arr)
    assert any(hit["path"].startswith("sha256:") and hit["dist"] == 0.0 for hit in r)


def test_delete_image_tokenless_path_dynamic_mapping(backend, requires_download):
    """Tokenless identifiers are deletable on dynamically mapped indexes.

    The quickstart relies on dynamic mappings. A punctuation-only path produces
    no text tokens, so a match-only candidate query cannot find it; the exact
    keyword subfield must be included in the candidate query.
    """
    name = random_index_name("test_dynamic_delete")
    backend.client.indices.create(index=name)
    try:
        driver = backend.driver(backend.client, index=name)
        driver.add_image("!!!", img="test1.jpg", refresh_after=True)
        assert driver.delete_image("!!!") == 1
    finally:
        with suppress(backend.exc.NotFoundError):
            backend.client.indices.delete(index=name)


def test_delete_image_with_limit(ses):
    """delete_image honors the same candidate scan limit as delete_duplicates."""
    for i in range(3):
        ses.add_image("test1.jpg", refresh_after=(i == 2))

    assert ses.delete_image("test1.jpg", limit=2) == 2
    sleep(1)
    r = ses.search_image("test1.jpg")
    assert len(r) == 1
    assert r[0]["path"] == "test1.jpg"
