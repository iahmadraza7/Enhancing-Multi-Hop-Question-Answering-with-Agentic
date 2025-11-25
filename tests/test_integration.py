"""
End-to-end integration tests for the complete ReAct system.
"""

import tempfile
from pathlib import Path

import pytest

from src.agent.actions import ReActActions
from src.agent.react_loop import ReActLoop
from src.data.hotpot_loader import HotpotContext, HotpotExample
from src.data.wiki_corpus_builder import Passage, WikiCorpusBuilder
from src.llm import DummyLLM
from src.retrieval.dense_index_faiss import DenseRetriever


class TestIntegration:
    """End-to-end integration tests."""

    def test_full_pipeline(self):
        """Test complete pipeline: data → corpus → index → retrieval → agent."""
        # Step 1: Create test data
        example = HotpotExample(
            id="test_1",
            question="What is Python?",
            answer="A programming language",
            context=[
                HotpotContext(
                    title="Python",
                    sentences=["Python is a high-level programming language.", "It is widely used."],
                ),
            ],
        )

        # Step 2: Build corpus
        builder = WikiCorpusBuilder()
        builder.add_example(example, join_sentences=True)
        passages = builder.get_passages()
        assert len(passages) > 0

        # Step 3: Build index
        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")
        retriever.build_index(passages, batch_size=2)
        assert retriever.index is not None

        # Step 4: Test retrieval
        results = retriever.search("programming language", top_k=1)
        assert len(results) > 0

        # Step 5: Create agent
        actions = ReActActions(retriever=retriever)
        llm_client = DummyLLM()
        loop = ReActLoop(
            llm_client=llm_client,
            actions=actions,
            max_steps=3,
            task_type="hotpot",
        )

        # Step 6: Run agent
        trajectory = loop.run("What is Python?")
        assert trajectory is not None
        assert trajectory.question == "What is Python?"
        assert trajectory.final_answer is not None

    def test_corpus_to_index_to_search(self):
        """Test corpus building → indexing → searching flow."""
        # Create multiple passages
        passages = [
            Passage(doc_id=0, title="Python", text="Python is a programming language."),
            Passage(doc_id=1, title="Java", text="Java is another programming language."),
            Passage(doc_id=2, title="France", text="France is a country in Europe."),
        ]

        # Build index
        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")
        retriever.build_index(passages)

        # Search
        results = retriever.search("programming", top_k=2)
        assert len(results) == 2
        # Should retrieve programming-related passages
        assert any("programming" in r.text.lower() for r in results)

    def test_save_and_load_workflow(self):
        """Test saving and loading index workflow."""
        passages = [
            Passage(doc_id=0, title="Test", text="Test passage."),
        ]

        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")
        retriever.build_index(passages)

        with tempfile.TemporaryDirectory() as tmpdir:
            index_path = Path(tmpdir) / "index.bin"
            passages_path = Path(tmpdir) / "passages.parquet"

            # Save
            retriever.save_index(str(index_path), str(passages_path))

            # Load
            new_retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")
            new_retriever.load_index(str(index_path), str(passages_path))

            # Verify
            assert len(new_retriever.passages) == 1
            results = new_retriever.search("test", top_k=1)
            assert len(results) > 0

    def test_react_with_retrieval(self):
        """Test ReAct loop with actual retrieval."""
        # Setup
        passages = [
            Passage(doc_id=0, title="Python", text="Python is a programming language created by Guido van Rossum."),
        ]

        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")
        retriever.build_index(passages)

        actions = ReActActions(retriever=retriever)
        llm_client = DummyLLM()
        loop = ReActLoop(
            llm_client=llm_client,
            actions=actions,
            max_steps=5,
        )

        trajectory = loop.run("What is Python?")
        assert trajectory.total_steps > 0
        # Should have at least one search action or finish
        search_steps = [s for s in trajectory.steps if s.action_type == "search"]
        finish_steps = [s for s in trajectory.steps if s.action_type == "finish"]
        assert len(search_steps) > 0 or len(finish_steps) > 0 or trajectory.final_answer is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

