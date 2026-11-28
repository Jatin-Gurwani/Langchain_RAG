"""Ingestion script for AI Engineering.pdf into the evaluation vector collection.

Uses core.loader.SmartLoaderManager, core.chunking.recursive_chunking,
and core.vectordb.add_chunks.
"""

import os
import sys
from pathlib import Path

# Ensure workspace root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Default to chroma if not specified
if "VECTOR_DB_PROVIDER" not in os.environ:
    os.environ["VECTOR_DB_PROVIDER"] = "chroma"

from config.schema import get_settings
get_settings.cache_clear()

from core.vectordb import (
    get_vector_db,
    create_collection,
    get_collection_list,
    get_collection_stats,
    add_chunks,
)
from core.loader import SmartLoaderManager
from core.chunking import recursive_chunking

COLLECTION_NAME = "ai_engineering"
PDF_PATH = "docs/AI Engineering.pdf"


def ingest_document(pdf_path: str = PDF_PATH, collection_name: str = COLLECTION_NAME, force: bool = False):
    print(f"Checking collection '{collection_name}'...")
    active_collections = get_collection_list()
    if collection_name not in active_collections:
        print(f"Creating collection '{collection_name}'...")
        status = create_collection(collection_name)
        print(f"Create collection status: {status}")

    stats = get_collection_stats(collection_name)
    total_chunks = stats.get("total_chunks", 0)
    print(f"Current collection stats: {stats}")

    if total_chunks > 100 and not force:
        print(f"Collection '{collection_name}' already contains {total_chunks} chunks. Skipping ingestion.")
        return total_chunks

    print(f"Loading '{pdf_path}'...")
    loader = SmartLoaderManager()
    docs = loader.fetch_pdf_attachment(pdf_path)
    file_name = Path(pdf_path).name

    for doc in docs:
        doc.metadata["file_type"] = ".pdf"
        doc.metadata["file_name"] = file_name

    print(f"Loaded {len(docs)} pages. Splitting into chunks...")
    chunks = recursive_chunking(docs)
    print(f"Created {len(chunks)} chunks. Ingesting into vector store '{collection_name}'...")

    db = get_vector_db(collection_name)
    res = add_chunks(db, chunks, batch_size=50)
    print(f"Ingestion result: {res}")

    new_stats = get_collection_stats(collection_name)
    print(f"Updated collection stats: {new_stats}")
    return new_stats.get("total_chunks", 0)


if __name__ == "__main__":
    force_run = "--force" in sys.argv
    ingest_document(force=force_run)
