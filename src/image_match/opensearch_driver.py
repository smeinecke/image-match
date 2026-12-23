from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, override

from .elasticsearch_driver import SignatureES

if TYPE_CHECKING:
    from opensearchpy import OpenSearch


def _search_params(size: int | None = None) -> dict[str, Any]:
    """Build the params dict for an opensearch-py search call.

    opensearch-py reserves the 'timeout' kwargs for the HTTP request timeout,
    so the query-level timeout is carried in the search body instead. 'size'
    can still go through params.
    """
    return {"size": size} if size is not None else {}


def _with_query_timeout(body: dict[str, Any], timeout: str) -> dict[str, Any]:
    """Attach the server-side search timeout without mutating the query body."""
    return {**body, "timeout": timeout}


def _index_kwargs(index: str, rec: dict[str, Any], refresh_after: bool) -> dict[str, Any]:
    """Build the kwargs for an opensearch-py index() call (sync or async client).

    opensearch-py's index() still takes a 'body' parameter, and refresh is a
    params string rather than a bool.
    """
    rec["timestamp"] = datetime.now(UTC)
    return {"index": index, "body": rec, "params": {"refresh": "true" if refresh_after else "false"}}


class SignatureOpenSearch(SignatureES["OpenSearch"]):
    """OpenSearch driver for image-match.

    Shares the record format and query DSL with SignatureES -- OpenSearch is
    API-compatible with Elasticsearch 7.x for the operations used here. The
    only differences are in the opensearch-py client API: index() still takes
    a 'body' parameter, refresh is a params string, 'size' is passed through params, and the
    query timeout is carried in the search body because opensearch-py
    reserves timeout kwargs for transport timeouts.

    Install the client with the 'opensearch' extra:
        pip install image-match2[opensearch]

    Examples:
        >>> from opensearchpy import OpenSearch
        >>> from image_match.opensearch_driver import SignatureOpenSearch
        >>> os_client = OpenSearch()
        >>> ses = SignatureOpenSearch(os_client)
        >>> ses.add_image('https://upload.wikimedia.org/wikipedia/commons/thumb/e/ec/Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg/687px-Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg')
        >>> ses.search_image('https://upload.wikimedia.org/wikipedia/commons/thumb/e/ec/Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg/687px-Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg')
        [
         {'dist': 0.0,
          'id': 'AVM37nMg0osmmAxpPvx6',
          'path': 'https://upload.wikimedia.org/wikipedia/commons/thumb/e/ec/Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg/687px-Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg',
          'score': 0.28797293}
        ]

    """

    def __init__(
        self,
        es: OpenSearch,
        index: str = "images",
        timeout: str = "10s",
        size: int = 100,
        delete_duplicates_limit: int = 10000,
        minimum_should_match: int | str | None = None,
        use_filter_context: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Extra setup for OpenSearch

        Args:
            es (opensearchpy.OpenSearch): an instance of the opensearch-py client
            index (Optional[string]): a name for the OpenSearch index (default 'images')
            timeout (Optional[string]): server-side search timeout as an OpenSearch duration (default '10s')
            size (Optional[int]): maximum number of OpenSearch results (default 100)
            delete_duplicates_limit (Optional[int]): maximum number of duplicate candidates
                scanned per delete_duplicates call (default 10000)
            minimum_should_match (Optional[int | str]): require this many word
                clauses to match — e.g. 2 or "3<75%"; prunes low-overlap
                candidates on large indexes (default None = match any word)
            use_filter_context (Optional[bool]): wrap the word disjunction in a
                filter context so OpenSearch skips BM25 scoring entirely;
                faster on large indexes but the returned 'score' is constant
                (default False)
            *args (Optional): Variable length argument list to pass to base constructor
            **kwargs (Optional): Arbitrary keyword arguments to pass to base constructor

        """
        super().__init__(
            es,
            index,
            timeout,
            size,
            delete_duplicates_limit,
            minimum_should_match,
            use_filter_context,
            *args,
            **kwargs,
        )

    @override
    def _search(self, body: dict[str, Any]) -> Any:
        return self.es.search(
            index=self.index,
            body=_with_query_timeout(body, self.timeout),
            params=_search_params(self.size),
        )

    @override
    def insert_single_record(self, rec: dict[str, Any], refresh_after: bool = False) -> None:
        """Insert an image record.

        Args:
            rec (dict): an image record in the format returned by make_record
            refresh_after (Optional[boolean]): refresh the index after inserting,
                making the record searchable immediately (default False)

        """
        self.es.index(**_index_kwargs(self.index, rec, refresh_after))
