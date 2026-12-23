Getting started
===============
``image-match`` requires Python 3.13 or newer. Its scientific Python
dependencies (NumPy, Pillow, and scikit-image) are installed automatically by
pip. A database backend is optional if you only want to generate and compare
signatures locally.

Choose a backend
----------------
For searching a corpus, use one of the supported backends:

* Elasticsearch 7.x
* OpenSearch 2.x or 3.x
* MongoDB 4.4 or newer

The repository's Docker Compose stack is the easiest way to run them locally.
For example, to start OpenSearch 2.x on port 9201:

.. code-block:: bash

    $ docker compose up -d opensearch

Elasticsearch listens on port 9200, OpenSearch 3.x on port 9202, and MongoDB on
port 27017 in the compose configuration.

Install image-match
-------------------
Install the distribution and the extra for your backend:

.. code-block:: bash

    $ pip install "image-match2[opensearch]"       # OpenSearch
    $ pip install "image-match2[elasticsearch]"    # Elasticsearch
    $ pip install "image-match2[mongo]"            # MongoDB

The PyPI distribution is named ``image-match2``; the import package remains
``image_match``. Async driver variants are available as
``[elasticsearch-async]`` and ``[opensearch-async]``. Signature generation by
itself needs no backend extra:

.. code-block:: bash

    $ pip install image-match2

Build from source
-----------------
Clone the maintained repository and install the project with uv:

.. code-block:: bash

    $ git clone https://github.com/smeinecke/image-match.git
    $ cd image-match
    $ uv sync --all-extras

For a minimal local installation without the development tools, use pip from
the project directory instead:

.. code-block:: bash

    $ pip install .

Next steps
----------
Continue with :doc:`quickstart` for a minimal working example, or
:doc:`searches` for the complete search API.
