"""
Dense retrieval using sentence-transformers and FAISS.

Provides efficient similarity search over a corpus of passages
using pre-trained embedding models.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.data.wiki_corpus_builder import Passage


@dataclass
class RetrievalResult:
    """Result of a single retrieval query."""

    doc_id: int
    title: str
    text: str
    score: float
    sentence_idx: Optional[int] = None


class DenseRetriever:
    """Dense retriever using sentence-transformers and FAISS."""

    def __init__(
        self,
        model_name: str = "multi-qa-mpnet-base-dot-v1",
        device: str = "cpu",
    ):
        """
        Initialize the dense retriever.

        Args:
            model_name: Hugging Face model ID for sentence-transformers.
            device: Device to run embeddings on ("cpu" or "cuda").
        """
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

        self.index: Optional[faiss.IndexFlatIP] = None
        self.passages: List[Passage] = []
        self.passage_embeddings: Optional[np.ndarray] = None

    def build_index(self, passages: List[Passage], batch_size: int = 32) -> None:
        """
        Build FAISS index from passages.

        Args:
            passages: List of Passage objects to index.
            batch_size: Batch size for embedding computation.
        """
        if not passages:
            raise ValueError("Cannot build index with zero passages.")

        self.passages = passages

        # Compute embeddings in batches
        texts = [p.text for p in passages]
        embeddings_list = []

        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding passages"):
            batch_texts = texts[i : i + batch_size]
            batch_embeddings = self.model.encode(
                batch_texts,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            embeddings_list.append(batch_embeddings)

        self.passage_embeddings = np.vstack(embeddings_list).astype(np.float32)

        # Normalize for cosine similarity
        faiss.normalize_L2(self.passage_embeddings)

        # Create FAISS index
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(self.passage_embeddings)

    def search(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """
        Search for passages similar to the query.

        Args:
            query: Query text.
            top_k: Number of top results to return.

        Returns:
            List of RetrievalResult objects, sorted by score (descending).
        """
        if self.index is None or len(self.passages) == 0:
            raise RuntimeError("Index not built. Call build_index() first.")

        # Encode query
        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding.reshape(1, -1))

        # Search
        distances, indices = self.index.search(query_embedding.reshape(1, -1), top_k)

        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx == -1:  # Invalid index
                continue
            passage = self.passages[idx]
            results.append(
                RetrievalResult(
                    doc_id=passage.doc_id,
                    title=passage.title,
                    text=passage.text,
                    score=float(distance),
                    sentence_idx=passage.sentence_idx,
                )
            )

        return results

    def save_index(self, index_path: str, passages_path: str) -> None:
        """
        Save FAISS index and passages to disk.

        Args:
            index_path: Path to save FAISS index.
            passages_path: Path to save passages (parquet or jsonl).
        """
        if self.index is None:
            raise RuntimeError("No index to save. Build index first.")

        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        Path(passages_path).parent.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, index_path)

        # Save passages
        if passages_path.endswith(".parquet"):
            import pandas as pd

            data = [p.to_dict() for p in self.passages]
            df = pd.DataFrame(data)
            df.to_parquet(passages_path, index=False)
        else:
            import json

            with open(passages_path, "w", encoding="utf-8") as f:
                for passage in self.passages:
                    f.write(json.dumps(passage.to_dict()) + "\n")

    def load_index(self, index_path: str, passages_path: str) -> None:
        """
        Load FAISS index and passages from disk.

        Args:
            index_path: Path to FAISS index file.
            passages_path: Path to passages file (parquet or jsonl).
        """
        # Load FAISS index
        self.index = faiss.read_index(index_path)

        # Load passages
        if passages_path.endswith(".parquet"):
            from src.data.wiki_corpus_builder import load_corpus_from_parquet

            self.passages = load_corpus_from_parquet(passages_path)
        else:
            from src.data.wiki_corpus_builder import load_corpus_from_jsonl

            self.passages = load_corpus_from_jsonl(passages_path)

    def get_stats(self) -> dict:
        """Get retriever statistics."""
        return {
            "model_name": self.model_name,
            "embedding_dim": self.embedding_dim,
            "num_passages": len(self.passages) if self.passages else 0,
            "index_built": self.index is not None,
        }

    def debug_query(
        self,
        query: str,
        top_k: int = 5,
        expected_keywords: Optional[List[str]] = None,
    ) -> List[RetrievalResult]:
        """
        Run a quick retrieval sanity check and print the top passages.

        Args:
            query: Query text to inspect.
            top_k: Number of top passages to display.
            expected_keywords: Optional keywords that should appear in the results.

        Returns:
            List of RetrievalResult objects retrieved for inspection.
        """
        results = self.search(query, top_k=top_k)

        print(f"\n[Retrieval Debug] Query: {query}")
        if not results:
            print("No passages returned. Consider rebuilding the index.")
            return results

        for idx, passage in enumerate(results, start=1):
            snippet = passage.text[:200].replace("\n", " ")
            print(
                f"{idx:02d}. {passage.title} (sent {getattr(passage, 'sentence_idx', 'N/A')}): "
                f"{snippet}{'...' if len(passage.text) > 200 else ''}"
            )

        if expected_keywords:
            haystack = " ".join(p.title + " " + p.text for p in results).lower()
            missing = [kw for kw in expected_keywords if kw.lower() not in haystack]
            if missing:
                print(
                    "[Retrieval Debug] Warning: expected keywords not found in top results "
                    f"({missing}). The index may be misaligned; consider rebuilding."
                )

        return results

