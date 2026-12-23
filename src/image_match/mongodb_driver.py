from __future__ import annotations

from datetime import UTC, datetime
from multiprocessing import cpu_count
from queue import Empty, Queue
from threading import Thread
from typing import TYPE_CHECKING, Any, override

import numpy as np

from .signature_database_base import PreFilter, SignatureDatabaseBase, normalized_distance

_WORD_INDEX_NAME = "image_match_words"

if TYPE_CHECKING:
    from pymongo.collection import Collection


class SignatureMongo(SignatureDatabaseBase):
    """MongoDB driver for image-match"""

    def __init__(self, collection: Collection[dict[str, Any]], *args: Any, **kwargs: Any) -> None:
        """Additional MongoDB setup

        Args:
            collection (collection): a MongoDB collection instance
            args (Optional): Variable length argument list to pass to base constructor
            kwargs (Optional): Arbitrary keyword arguments to pass to base constructor

        Examples:
            >>> from image_match.mongodb_driver import SignatureMongo
            >>> from pymongo import MongoClient
            >>> client = MongoClient(connect=False)
            >>> c = client.images.images
            >>> ses = SignatureMongo(c)
            >>> ses.add_image('https://upload.wikimedia.org/wikipedia/commons/thumb/e/ec/Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg/687px-Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg')
            >>> ses.search_image('https://upload.wikimedia.org/wikipedia/commons/thumb/e/ec/Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg/687px-Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg')
            [
             {'dist': 0.0,
              'id': 'AVM37nMg0osmmAxpPvx7',
              'path': 'https://upload.wikimedia.org/wikipedia/commons/thumb/e/ec/Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg/687px-Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg',
              'score': 0.28797293}
            ]

        """
        self.collection = collection
        self.index_names: list[str] = []
        # Extract index fields, if any exist yet
        if self.collection.count_documents({}) > 0:
            self._load_index_names()

        super().__init__(*args, **kwargs)

    @override
    def search_single_record(
        self,
        rec: dict[str, Any],
        pre_filter: PreFilter = None,
        *,
        n_parallel_words: int | None = 4,
        word_limit: int | None = None,
        process_timeout: float | None = None,
        maximum_matches: int = 1000,
    ) -> list[dict[str, Any]]:
        """Search for a matching image record.

        Args:
            rec (dict): an image record in the format returned by make_record
            pre_filter (Optional[dict]): additional query conditions merged into
                each find query (default None)
            n_parallel_words (Optional[int]): number of words to scan in parallel;
                if None, uses cpu_count() (default 4)
            word_limit (Optional[int]): only scan this many words; if None, all
                N words are used (default None)
            process_timeout (Optional[float]): seconds to wait for a worker result
                before giving up; None waits indefinitely (default None)
            maximum_matches (Optional[int]): if a word matches more records than
                this, the word is considered non-discriminatory and skipped
                (default 1000)

        Returns:
            a list of dicts representing unique matches

        """
        if n_parallel_words is None:
            n_parallel_words = cpu_count()
        if n_parallel_words < 1:
            raise ValueError("n_parallel_words must be at least 1")

        if word_limit is None:
            word_limit = self.N

        initial_q = self._word_query_queue(rec, word_limit)
        queue_empty = False

        # create a set of unique results, using MongoDB _id field
        unique_results = set()

        match_list = []

        while True:
            # isolate each batch: a worker that outlives process_timeout must not
            # have its late completion consumed as if it belonged to a later worker
            results_q: Queue[dict[str, Any] | str | BaseException] = Queue()

            # build children threads, taking cursors from in_process queue first, then initial queue
            p = []
            while len(p) < n_parallel_words:
                word_pair = initial_q.get()
                if word_pair == "STOP":
                    # if we reach the sentinel value, set the flag and stop queuing threads
                    queue_empty = True
                    break
                p.append(
                    Thread(
                        target=get_next_match,
                        daemon=True,
                        args=(results_q, word_pair, self.collection, np.array(rec["signature"]), self.distance_cutoff, maximum_matches, pre_filter),
                    )
                )

            if not p:
                break

            for thread in p:
                thread.start()
            # collect results, taking care not to return the same result twice

            num_workers = len(p)

            worker_errors = []
            while num_workers:
                try:
                    results = results_q.get(timeout=process_timeout)
                except Empty:
                    num_workers = 0
                    break
                if isinstance(results, str):  # "STOP" sentinel
                    num_workers -= 1
                elif isinstance(results, BaseException):
                    worker_errors.append(results)
                    num_workers -= 1
                else:
                    for key in results:
                        if key not in unique_results:
                            unique_results.add(key)
                            match_list.append(results[key])

            for thread in p:
                # bound the wait so a timed-out search doesn't block on stragglers;
                # workers are daemon threads and their late results are discarded
                thread.join(timeout=process_timeout)
            if worker_errors:
                raise worker_errors[0]

            # yield a set of results
            if queue_empty:
                break

        return match_list

    def _word_query_queue(self, rec: dict[str, Any], word_limit: int) -> Queue[dict[str, Any] | str]:
        """Build the work queue of {word_field: word_value} lookups.

        Lazily repopulates index_names if the collection was populated after
        this instance was created, and ends with a 'STOP' sentinel.

        Args:
            rec (dict): an image record in the format returned by make_record
            word_limit (int): only use this many word fields

        Returns:
            a Queue of single-entry dicts, terminated by 'STOP'

        """
        # index_names may be empty if the collection was populated after
        # this instance was created; try to pick the fields up lazily
        if not self.index_names:
            self._load_index_names()

        initial_q: Queue[dict[str, Any] | str] = Queue()
        for field_name in self.index_names[:word_limit]:
            # a field may be absent from rec if the index was built with a
            # different N (number of words); skip instead of raising KeyError
            if field_name in rec:
                initial_q.put({field_name: rec[field_name]})

        # enqueue a sentinel value so we know we have reached the end of the queue
        initial_q.put("STOP")
        return initial_q

    @override
    def insert_single_record(self, rec: dict[str, Any]) -> None:
        """Insert an image record, creating the word indexes if needed.

        Args:
            rec (dict): an image record in the format returned by make_record

        """
        rec["timestamp"] = datetime.now(UTC)
        if not self.index_names:
            self._load_index_names(rec)
        if self._word_indexes_missing():
            self.index_collection()

        self.collection.insert_one(rec)

    @override
    def insert_records(self, records: list[dict[str, Any]], **kwargs: Any) -> int:
        """Bulk-insert pre-made records via insert_many (see add_images).

        Creates the word indexes on first insert, like insert_single_record.

        Args:
            records (list[dict]): image records in the format returned by make_record
            **kwargs: accepted for API parity, ignored

        Returns:
            the number of inserted records

        """
        if not records:
            return 0

        for rec in records:
            rec["timestamp"] = datetime.now(UTC)
        if not self.index_names:
            self._load_index_names(records[0])
        if self._word_indexes_missing():
            self.index_collection()

        result = self.collection.insert_many(records)
        return len(result.inserted_ids)

    def delete_image(self, path: str) -> int:
        """Delete all records whose path equals `path`.

        Args:
            path (string): path value to remove entirely from the collection

        Returns:
            the number of documents deleted

        """
        return self.collection.delete_many({"path": path}).deleted_count

    def index_collection(self) -> None:
        """Index the collection's simple-word fields with one wildcard index.

        MongoDB keeps files open per index and permits at most 64 indexes per
        collection. One wildcard index covering the word fields therefore scales
        much better than the historical layout of one index per word field.
        """
        if not self.index_names:
            self._load_index_names()
        if not self.index_names:
            return
        self.collection.create_index(
            [("$**", 1)],
            name=_WORD_INDEX_NAME,
            wildcardProjection=dict.fromkeys(self.index_names, 1),
        )

    def _word_indexes_missing(self) -> bool:
        """Return whether any simple-word field lacks a usable index."""
        if not self.index_names:
            return True
        indexed_fields = set()
        for spec in self.collection.index_information().values():
            keys = spec.get("key") if isinstance(spec, dict) else None
            if not keys:
                continue
            first_key, direction = keys[0]
            unusable = bool(spec.get("hidden")) or "partialFilterExpression" in spec
            if first_key == "$**":
                if len(keys) == 1 and not unusable and self._wildcard_index_covers_words(spec):
                    return False
                continue
            if not unusable and direction in (1, -1):
                indexed_fields.add(first_key)

        # Collections created by older image-match versions have one leading
        # index per word field. Keep recognizing that layout so upgrading does
        # not add a redundant wildcard index to a collection already at the
        # server-side index limit.
        return any(name not in indexed_fields for name in self.index_names)

    def _wildcard_index_covers_words(self, spec: dict[str, Any]) -> bool:
        """Return whether a wildcard index spec covers every simple-word field."""
        projection = spec.get("wildcardProjection")
        if projection is None:
            # An unprojected wildcard index covers all user fields.
            return True

        values = [value for field, value in projection.items() if field != "_id"]
        if any(bool(value) for value in values):
            # Inclusion projection: every word field must be listed explicitly.
            return all(bool(projection.get(name)) for name in self.index_names)
        if any(not bool(value) for value in values):
            # Exclusion projection: word fields are covered unless excluded explicitly.
            return all(bool(projection.get(name, True)) for name in self.index_names)

        # _id is the one field that may accompany either projection kind. By
        # itself, {_id: 1} is an inclusion projection that covers no word
        # fields, while {_id: 0} excludes only _id and covers everything else.
        return not bool(projection.get("_id", False))

    def _load_index_names(self, record: dict[str, Any] | None = None) -> None:
        """Read simple-word field names from a record or sample document."""
        doc = record if record is not None else self.collection.find_one({}) or {}
        self.index_names = [field for field in doc if field.startswith("simple_word_")]


def get_next_match(
    result_q: Queue[dict[str, Any] | str | BaseException],
    word: dict[str, Any],
    collection: Collection[dict[str, Any]],
    signature: np.ndarray,
    cutoff: float = 0.5,
    max_in_cursor: int = 100,
    pre_filter: PreFilter = None,
) -> None:
    """Given a cursor, iterate through matches

    Scans a cursor for word matches below a distance threshold.
    Exhausts a cursor, possibly enqueuing many matches
    Note that placing this function outside the SignatureCollection
    class breaks encapsulation.  This is done for compatibility with
    multiprocessing.

    Args:
        result_q (queue.Queue): a queue in which to queue results
        word (dict): {word_name: word_value} dict to scan against
        collection (collection): a pymongo collection
        signature (numpy.ndarray): signature array to match against
        cutoff (Optional[float]): normalized distance limit (default 0.5)
        max_in_cursor (Optional[int]): if more than max_in_cursor matches are in the cursor,
            ignore this cursor; this column is not discriminatory (default 100)
        pre_filter (Optional[dict]): additional query conditions merged into the
            find query (default None)

    """
    try:
        query = dict(word)
        if pre_filter:
            # $and preserves intersection semantics even if the filter also
            # mentions the word field; a flat update would silently replace it
            filters = [query, *pre_filter] if isinstance(pre_filter, list) else [query, pre_filter]
            query = {"$and": filters}

        # fetch up to max_in_cursor+1 docs in one round trip; if the word
        # matches more than that it is probably non-discriminatory - skip it
        curs = collection.find(query, projection=["_id", "signature", "path", "metadata"]).limit(max_in_cursor + 1)
        recs = list(curs)
        if len(recs) <= max_in_cursor:
            for rec in recs:
                dist = normalized_distance(np.reshape(signature, (1, signature.size)), np.array(rec["signature"]))[0]
                if dist < cutoff:
                    # put a fresh dict per match; sharing a growing dict across
                    # the queue races with the consumer iterating it
                    result_q.put({rec["_id"]: {"dist": dist, "path": rec.get("path"), "id": rec["_id"], "metadata": rec.get("metadata")}})
    except BaseException as exc:
        # threads cannot propagate exceptions to the consumer; report the
        # failure as the worker's completion item instead of silently
        # turning a backend error into an empty or partial result set
        result_q.put(exc)
    else:
        result_q.put("STOP")
