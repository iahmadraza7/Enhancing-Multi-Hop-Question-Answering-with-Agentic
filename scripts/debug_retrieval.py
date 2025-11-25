"""
Quick utility to inspect dense retrieval results for a query.

Helps verify that the FAISS index and corpus are aligned with expectations.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.dense_index_faiss import DenseRetriever
from src.utils.config import get_hotpot_config


def main():
    parser = argparse.ArgumentParser(description="Debug dense retrieval results")
    parser.add_argument("query", type=str, help="Query to send to the retriever")
    parser.add_argument(
        "--expected",
        type=str,
        nargs="*",
        default=None,
        help="List of keywords that should appear in retrieved snippets",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of passages to display (default: 5)",
    )
    parser.add_argument(
        "--index-path",
        type=str,
        default=None,
        help="Override FAISS index path (defaults to config)",
    )
    parser.add_argument(
        "--passages-path",
        type=str,
        default=None,
        help="Override passages parquet/jsonl path (defaults to config)",
    )
    args = parser.parse_args()

    config = get_hotpot_config()
    index_path = args.index_path or config.data.faiss_index_path
    passages_path = args.passages_path or config.data.wiki_passages_path

    retriever = DenseRetriever(
        model_name=config.retrieval.embedding_model,
        device=config.retrieval.embedding_device,
    )
    retriever.load_index(index_path=index_path, passages_path=passages_path)

    retriever.debug_query(
        query=args.query,
        top_k=args.top_k,
        expected_keywords=args.expected,
    )


if __name__ == "__main__":
    main()

