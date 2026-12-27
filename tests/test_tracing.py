import os

from langsmith import utils as langsmith_utils


def test_langsmith_tracing_is_disabled_in_tests():
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert os.environ["LANGSMITH_TRACING_V2"] == "false"
    assert os.environ["LANGCHAIN_TRACING"] == "false"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"
    assert langsmith_utils.tracing_is_enabled() is False

