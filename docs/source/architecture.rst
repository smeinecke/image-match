Architecture
============
image-match is a **library, not a service**. There is no HTTP API and no
server process of its own: your application calls the Python API, and the
drivers talk to a database you operate. Everything in the repository falls
into four layers.

.. mermaid::

    flowchart TB
        subgraph input["your application"]
            A["paths · URLs · bytes · ndarrays"]
        end
        subgraph sig["1 · signature algorithm — goldberg.py"]
            B["ImageSignature<br/>decode → greyscale → crop<br/>grid → differentials → quantize"]
        end
        subgraph base["2 · record pipeline — signature_database_base.py"]
            C["make_record<br/>signature + 63 word integers<br/>+ path + metadata"]
            D["SignatureDatabaseBase<br/>add/search orchestration, validation"]
        end
        subgraph drivers["3 · backend drivers"]
            E["Elasticsearch /<br/>OpenSearch (word index)"]
            F["OpenSearch k-NN<br/>(vector index)"]
            G["MongoDB<br/>(word index)"]
        end
        subgraph db["4 · your database"]
            H[("index")]
        end
        A --> B --> C --> D
        D --> E --> H
        D --> F --> H
        D --> G --> H

The signature algorithm
-----------------------
``src/image_match/goldberg.py`` is self-contained pure numpy/Pillow code with
no database imports. ``ImageSignature`` turns any supported input into a
648-dimensional int8 vector (for the default parameters); see
:doc:`signatures` for the step-by-step pipeline and the input decoding
contract. Because this layer is independent, signature generation and
comparison work with no backend at all.

The record pipeline
-------------------
``src/image_match/signature_database_base.py`` converts a signature into a
storable record. The 648 values are split into ``N = 63`` overlapping words of
``k = 16`` values, each squeezed to {-1, 0, 1} and encoded as one base-3
integer. The record is a plain dict::

    {
        "path": "...",            # identifier you passed in
        "signature": [...],       # the 648 int8 values, for exact rescoring
        "simple_word_0": 42429541,  # ... up to simple_word_62
        "metadata": {...},        # optional, yours
        "timestamp": ...,         # added by the driver at insert time
    }

``SignatureDatabaseBase`` is the abstract parent every driver shares. It owns
input validation, ``add_image``/``add_images`` (including orientation variants
and chunking), ``search_image`` orchestration, and result deduplication. The
invariant behind the whole design: **candidate generation is approximate and
cheap, final scoring is exact and client-side**. Whatever the backend returns
as candidates is rescored with the real normalized distance and filtered by
``distance_cutoff``, so hit semantics are identical across backends.

The backend drivers
-------------------
A driver implements storage and candidate generation. The inheritance tree
shares nearly all logic:

.. code-block:: text

    SignatureDatabaseBase
    ├── SignatureES                  Elasticsearch word index
    │   └── SignatureOpenSearch      same query DSL, opensearch-py client shape
    │       └── SignatureOpenSearchKNN   ANN candidates instead of word terms
    ├── AsyncSignatureES             coroutine mirrors of the sync chain
    │   └── AsyncSignatureOpenSearch
    │       └── AsyncSignatureOpenSearchKNN
    └── SignatureMongo               MongoDB word index, threaded word scans

The two query paths:

* **Word index** (all drivers except the k-NN pair): the record's 63 word
  integers become exact-match term clauses in one disjunction. This is a
  classic inverted-index lookup - deterministic, no graph memory, fast even
  on modest hardware.
* **k-NN / ANN** (OpenSearch k-NN drivers only): the query signature itself
  is searched against a ``knn_vector`` HNSW index. Scales to very large
  collections but is approximate and memory-hungry; see the warning in
  :doc:`backends`.

Both paths end in the same client-side rescore, so they can run side by side
on one hybrid index (see :doc:`migration`). The async drivers are coroutine
mirrors: decoding and signature generation run in worker threads, only
database I/O is truly async.

Tools and tests
---------------
``tools/migrate_to_knn.py`` is the production migration CLI documented in
:doc:`migration`; ``tools/make_signature_figures.py`` regenerates the figures
in :doc:`signatures`. Tests are split three ways: unit tests with mocked
clients (``tests/test_*_unit.py``, plus ``test_goldberg.py`` for the algorithm
itself), integration tests against the real backends in the Docker Compose
stack (``test_search_drivers.py``, ``test_knn_driver.py``,
``test_migration.py`` and friends), and the mutation suite run by CI.

Writing your own backend
------------------------
Subclass ``SignatureDatabaseBase`` and implement ``search_single_record`` and
``insert_single_record`` - the base class handles everything else. The end of
:doc:`backends` walks through it. The contract your implementation must keep:
candidates may be approximate, but every hit you return is rescored
client-side, so returning more candidates only costs time, never correctness.
