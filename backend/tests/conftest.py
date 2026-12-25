"""Test defaults, set before any test module imports the app.

Tests never call a cloud service, even on a computer whose backend/.env holds a Backboard key.
The end-to-end tests poll and import far faster than a person would, so the abuse limits are raised
here. test_guard.py lowers them again, per test, to prove they work.
"""

import os

os.environ["CUT_LLM"] = "local"
os.environ["ELASTICSEARCH_URL"] = ""  # search tests turn it on themselves
os.environ["CUT_INTENT_FALLBACK"] = "0"  # its tests turn it on themselves
os.environ.setdefault("CUT_RATE_LIMIT_PER_MIN", "1000000")
os.environ.setdefault("CUT_RATE_LIMIT_HEAVY_PER_MIN", "1000000")
os.environ.setdefault("CUT_MIN_FREE_MB", "0")
os.environ.setdefault("CUT_MAX_PENDING_JOBS", "1000")
os.environ.pop("CUT_API_TOKEN", None)  # a token in the developer's shell would make every test 401

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def no_cached_model_answers():
    """One test's model answer must not answer the next test's question."""
    from cut import llm

    llm.clear_cache()
