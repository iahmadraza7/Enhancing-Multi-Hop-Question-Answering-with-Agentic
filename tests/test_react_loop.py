"""
Tests for ReAct loop and actions.
"""

import pytest

from src.agent.actions import (
    ReActActions,
    format_passages_for_display,
    parse_action_string,
)
from src.agent.react_loop import ReActLoop, ReActStep, ReActTrajectory
from src.data.wiki_corpus_builder import Passage
from src.llm import DummyLLM
from src.retrieval.dense_index_faiss import DenseRetriever, RetrievalResult


class TestReActActions:
    """Test ReAct actions."""

    def test_actions_initialization(self):
        """Test ReActActions initialization."""
        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")
        actions = ReActActions(retriever=retriever)
        assert actions.retriever is not None
        assert len(actions.context_passages) == 0

    def test_clear_context(self):
        """Test context clearing."""
        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")
        actions = ReActActions(retriever=retriever)
        actions.context_passages = [RetrievalResult(doc_id=0, title="A", text="B", score=0.5)]
        actions.clear_context()
        assert len(actions.context_passages) == 0

    def test_parse_action_string(self):
        """Test action string parsing."""
        action_type, arg = parse_action_string("search[test query]")
        assert action_type == "search"
        assert arg == "test query"

        action_type, arg = parse_action_string("lookup[text]")
        assert action_type == "lookup"
        assert arg == "text"

        action_type, arg = parse_action_string("finish[answer]")
        assert action_type == "finish"
        assert arg == "answer"

        # Test invalid format
        with pytest.raises(ValueError):
            parse_action_string("invalid")

    def test_format_passages_for_display(self):
        """Test passage formatting."""
        passages = [
            RetrievalResult(doc_id=0, title="Title1", text="Short text", score=0.8),
            RetrievalResult(doc_id=1, title="Title2", text="Another passage", score=0.7),
        ]
        formatted = format_passages_for_display(passages)
        assert "Title1" in formatted
        assert "Title2" in formatted
        assert len(formatted) > 0


class TestReActLoop:
    """Test ReAct loop."""

    def test_react_loop_initialization(self):
        """Test ReActLoop initialization."""
        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")
        retriever.build_index([Passage(doc_id=0, title="Test", text="Test passage.")])

        actions = ReActActions(retriever=retriever)
        llm_client = DummyLLM()
        loop = ReActLoop(
            llm_client=llm_client,
            actions=actions,
            max_steps=5,
            task_type="hotpot",
        )
        assert loop.max_steps == 5
        assert loop.task_type == "hotpot"

    def test_react_trajectory(self):
        """Test ReActTrajectory."""
        trajectory = ReActTrajectory(question="Test?", task_type="hotpot")
        assert trajectory.question == "Test?"
        assert trajectory.task_type == "hotpot"
        assert len(trajectory.steps) == 0
        assert trajectory.final_answer is None

        step = ReActStep(
            step_number=1,
            thought="Test thought",
            action="search[test]",
            action_type="search",
            observation="Test observation",
        )
        trajectory.add_step(step)
        assert len(trajectory.steps) == 1

        trajectory_dict = trajectory.to_dict()
        assert "question" in trajectory_dict
        assert "steps" in trajectory_dict

    def test_parse_llm_output(self):
        """Test LLM output parsing."""
        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")
        retriever.build_index([Passage(doc_id=0, title="Test", text="Test.")])

        actions = ReActActions(retriever=retriever)
        llm_client = DummyLLM()
        loop = ReActLoop(
            llm_client=llm_client,
            actions=actions,
            max_steps=3,
        )

        output = """Thought: I need to search.
Action: search[test]
"""
        thought, action = loop._parse_llm_output(output)
        assert "search" in thought.lower() or len(thought) > 0
        assert "search" in action.lower()

    def test_run_react_loop(self):
        """Test running ReAct loop."""
        retriever = DenseRetriever(model_name="all-MiniLM-L6-v2", device="cpu")
        retriever.build_index([Passage(doc_id=0, title="Test", text="Test passage.")])

        actions = ReActActions(retriever=retriever)
        llm_client = DummyLLM()

        loop = ReActLoop(
            llm_client=llm_client,
            actions=actions,
            max_steps=3,
        )

        trajectory = loop.run("Test question?")
        assert trajectory is not None
        assert trajectory.question == "Test question?"
        assert len(trajectory.steps) > 0
        assert trajectory.final_answer is not None


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])

