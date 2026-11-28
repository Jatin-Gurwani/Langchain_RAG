"""Pytest suite for RAG evaluation using DeepEval.

Run smoke test (5 questions):
    uv run deepeval test run tests/evals/test_rag.py

Run all 20 questions:
    $env:EVAL_DATASET="tests/evals/dataset_20.json"; uv run deepeval test run tests/evals/test_rag.py
"""

import os
import sys
from pathlib import Path
import pytest

# Ensure repo root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Default to chroma if not set
if "VECTOR_DB_PROVIDER" not in os.environ:
    os.environ["VECTOR_DB_PROVIDER"] = "chroma"

from config.schema import get_settings
get_settings.cache_clear()

from deepeval import assert_test
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.test_case import LLMTestCase

from core.vectordb import get_vector_db, retrieve_chunks
from core.chain import get_chain
from tests.evals.metrics import RAG_EVAL_METRICS, SMOKE_METRICS

# Determine dataset path from environment variable or default to 5-question smoke set
DEFAULT_DATASET = Path(__file__).parent / "dataset_5_smoke.json"
DATASET_PATH = Path(os.environ.get("EVAL_DATASET", str(DEFAULT_DATASET)))
COLLECTION_NAME = os.environ.get("EVAL_COLLECTION", "ai_engineering")

# Load goldens
dataset = EvaluationDataset()
if DATASET_PATH.exists():
    dataset.add_goldens_from_json_file(file_path=str(DATASET_PATH))
else:
    # Fallback to smoke dataset if custom path doesn't exist
    dataset.add_goldens_from_json_file(file_path=str(DEFAULT_DATASET))


@pytest.fixture(scope="module")
def rag_pipeline():
    """Initializes the vector store and chain once per test session."""
    db = get_vector_db(COLLECTION_NAME)
    chain = get_chain(db)
    return {"db": db, "chain": chain}


@pytest.mark.parametrize("golden", dataset.goldens)
def test_rag_pipeline(golden: Golden, rag_pipeline):
    """Evaluates one golden query against the RAG pipeline."""
    db = rag_pipeline["db"]
    chain = rag_pipeline["chain"]

    # 1. Retrieve contexts from vector store
    retrieved = retrieve_chunks(db=db, query=golden.input, k=5)
    retrieval_context = [doc.page_content for doc, _ in retrieved] if retrieved else ["No context found."]

    # 2. Invoke RAG chain for model output
    actual_output = chain.invoke({"question": golden.input, "history": []})

    # 3. Build test case
    test_case = LLMTestCase(
        input=golden.input,
        actual_output=str(actual_output),
        expected_output=golden.expected_output,
        retrieval_context=retrieval_context,
    )

    # 4. Assert using DeepEval metrics
    assert_test(test_case=test_case, metrics=RAG_EVAL_METRICS)
