"""
Cross-encoder based reranking for retrieval results.

Re-scores retrieved passages based on a cross-encoder model
to improve relevance of top-k results.
"""

from typing import List, Optional

import numpy as np
from sentence_transformers import CrossEncoder
from tqdm import tqdm

from src.retrieval.dense_index_faiss import RetrievalResult


class CrossEncoderReranker:
    """Reranker using cross-encoder models."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        batch_size: int = 64,
    ):
        """
        Initialize the cross-encoder reranker.

        Args:
            model_name: Hugging Face model ID for cross-encoder.
            device: Device to run model on ("cpu" or "cuda").
            batch_size: Batch size for inference.
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, device=device)

    def rerank(
        self,
        query: str,
        passages: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        Rerank passages using cross-encoder.

        Args:
            query: Query text.
            passages: List of RetrievalResult objects to rerank.
            top_k: Return top-k reranked results. If None, return all.

        Returns:
            Reranked list of RetrievalResult objects.
        """
        if not passages:
            return []

        # Prepare query-passage pairs
        pairs = [[query, p.text] for p in passages]

        # Score in batches
        scores = []
        for i in tqdm(
            range(0, len(pairs), self.batch_size), desc="Reranking", disable=True
        ):
            batch_pairs = pairs[i : i + self.batch_size]
            batch_scores = self.model.predict(batch_pairs, show_progress_bar=False)
            scores.extend(batch_scores)

        scores = np.array(scores)

        # Sort by score (descending)
        sorted_indices = np.argsort(-scores)

        # Create reranked results
        reranked = []
        for idx in sorted_indices:
            old_passage = passages[idx]
            reranked_passage = RetrievalResult(
                doc_id=old_passage.doc_id,
                title=old_passage.title,
                text=old_passage.text,
                score=float(scores[idx]),
                sentence_idx=getattr(old_passage, "sentence_idx", None),
            )
            reranked.append(reranked_passage)

        # Return top-k
        if top_k is not None:
            reranked = reranked[:top_k]

        return reranked


class BM25Reranker:
    """
    Simple BM25-based reranker (optional, stub).

    Could be expanded to use rank_bm25 library or similar.
    For now, serves as a placeholder for alternative reranking strategies.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25 reranker.

        Args:
            k1: BM25 parameter k1.
            b: BM25 parameter b.
        """
        self.k1 = k1
        self.b = b
        # TODO: Implement full BM25 if needed

    def rerank(
        self,
        query: str,
        passages: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        Rerank passages using BM25.

        Args:
            query: Query text.
            passages: List of RetrievalResult objects.
            top_k: Return top-k results. If None, return all.

        Returns:
            Reranked list of RetrievalResult objects (currently stub).
        """
        # Placeholder: return as-is
        # Full implementation would compute BM25 scores
        if top_k is not None:
            return passages[:top_k]
        return passages

