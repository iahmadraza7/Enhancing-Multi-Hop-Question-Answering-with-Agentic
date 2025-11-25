"""
Tests for retrieval modules.
"""

import tempfile
from pathlib import Path

import pytest

from src.data.wiki_corpus_builder import Passage
from src.retrieval.dense_index_faiss import DenseRetriever, RetrievalResult
from src.retrieval.reranker import BM25Reranker, CrossEncoderReranker


class TestDenseRetriever:
    """Test dense retriever with FAISS."""

    def test_retriever_initialization(self):
        """Test retriever initialization."""
        retriever = DenseRetriever(
            model_name="all-MiniLM-L6-v2",  # Smaller model for testing
            device="cpu",
        )
        assert retriever.model_name == "all-MiniLM-L6-v2"
        assert retriever.device == "cpu"
        assert retriever.embedding_dim > 0

    def test_build_index(self):
        """Test index building."""
        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")

        # Create test passages
        passages = [
            Passage(doc_id=0, title="Python", text="Python is a programming language."),
            Passage(doc_id=1, title="Java", text="Java is another programming language."),
            Passage(doc_id=2, title="France", text="France is a country in Europe."),
        ]

        retriever.build_index(passages, batch_size=2)
        assert retriever.index is not None
        assert len(retriever.passages) == 3
        assert retriever.passage_embeddings is not None

    def test_search(self):
        """Test search functionality."""
        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")

        passages = [
            Passage(doc_id=0, title="Python", text="Python is a programming language."),
            Passage(doc_id=1, title="Java", text="Java is another programming language."),
            Passage(doc_id=2, title="France", text="France is a country in Europe."),
        ]

        retriever.build_index(passages)

        # Search for programming language
        results = retriever.search("programming language", top_k=2)
        assert len(results) == 2
        assert all(isinstance(r, RetrievalResult) for r in results)
        assert all(r.score > 0 for r in results)

        # Python should be more relevant than France
        assert "Python" in results[0].title or "Java" in results[0].title

    def test_save_load_index(self):
        """Test saving and loading index."""
        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")

        passages = [
            Passage(doc_id=0, title="Test", text="Test passage."),
        ]

        retriever.build_index(passages)

        with tempfile.TemporaryDirectory() as tmpdir:
            index_path = Path(tmpdir) / "test_index.bin"
            passages_path = Path(tmpdir) / "test_passages.parquet"

            retriever.save_index(str(index_path), str(passages_path))
            assert index_path.exists()
            assert passages_path.exists()

            # Load in new retriever
            new_retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")
            new_retriever.load_index(str(index_path), str(passages_path))
            assert len(new_retriever.passages) == 1
            assert new_retriever.index is not None

    def test_get_stats(self):
        """Test statistics retrieval."""
        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")
        stats = retriever.get_stats()
        assert "model_name" in stats
        assert "embedding_dim" in stats
        assert "num_passages" in stats


class TestReranker:
    """Test reranker modules."""

    def test_cross_encoder_reranker_initialization(self):
        """Test cross-encoder reranker initialization."""
        reranker = CrossEncoderReranker(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
            device="cpu",
        )
        assert reranker.model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert reranker.device == "cpu"

    def test_rerank(self):
        """Test reranking functionality."""
        reranker = CrossEncoderReranker(device="cpu")

        # Create test results
        results = [
            RetrievalResult(doc_id=0, title="A", text="Python is a programming language.", score=0.8),
            RetrievalResult(doc_id=1, title="B", text="Java is another language.", score=0.7),
            RetrievalResult(doc_id=2, title="C", text="France is a country.", score=0.6),
        ]

        reranked = reranker.rerank("programming language", results, top_k=2)
        assert len(reranked) == 2
        assert all(isinstance(r, RetrievalResult) for r in reranked)
        # Programming-related passages should rank higher
        assert "programming" in reranked[0].text.lower() or "language" in reranked[0].text.lower()

    def test_bm25_reranker_stub(self):
        """Test BM25 reranker (stub implementation)."""
        reranker = BM25Reranker()
        results = [
            RetrievalResult(doc_id=0, title="A", text="Test", score=0.5),
        ]
        reranked = reranker.rerank("test", results, top_k=1)
        assert len(reranked) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

