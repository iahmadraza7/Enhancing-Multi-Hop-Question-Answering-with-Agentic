"""
End-to-end full pipeline test.

Tests complete workflow: data → corpus → index → retrieval → ReAct → verification → eval.
"""

import pytest

from src.agent.actions import ReActActions
from src.agent.react_loop import ReActLoop
from src.agent.self_verification import SelfVerifier
from src.data.hotpot_loader import HotpotContext, HotpotExample
from src.data.wiki_corpus_builder import Passage, WikiCorpusBuilder
from src.eval.eval_hotpot import evaluate_example
from src.eval.evidence_extraction import extract_hotpot_evidence
from src.llm import DummyLLM
from src.retrieval.dense_index_faiss import DenseRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.utils.config import get_hotpot_config


class TestFullPipeline:
    """Test complete end-to-end pipeline."""

    def test_full_hotpot_pipeline(self):
        """Test complete HotpotQA pipeline with verification."""
        # Step 1: Create test data
        example = HotpotExample(
            id="test_1",
            question="What is Python?",
            answer="A programming language",
            supporting_facts=[("Python", 0)],
            context=[
                HotpotContext(
                    title="Python",
                    sentences=[
                        "Python is a high-level programming language.",
                        "It was created by Guido van Rossum.",
                    ],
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

        # Step 4: Initialize reranker
        reranker = CrossEncoderReranker(device="cpu")

        # Step 5: Create actions
        config = get_hotpot_config()
        actions = ReActActions(
            retriever=retriever,
            reranker=reranker,
            config=config.retrieval,
        )

        # Step 6: Create LLM client
        llm_client = DummyLLM()

        # Step 7: Create verifier
        verifier = SelfVerifier(
            llm_generate=llm_client.generate,
            confidence_threshold=0.7,
        )

        # Step 8: Create ReAct loop
        react_loop = ReActLoop(
            llm_client=llm_client,
            actions=actions,
            max_steps=5,
            task_type="hotpot",
            verifier=verifier,
            config=config.agent,
        )

        # Step 9: Run agent
        trajectory = react_loop.run(example.question)
        assert trajectory is not None
        assert trajectory.question == example.question
        assert len(trajectory.steps) > 0
        assert trajectory.final_answer is not None

        # Step 10: Verify evidence was stored
        assert trajectory.retrieved_passages is not None

        # Step 11: Verify verification was run (if enabled)
        if config.agent.use_verification and trajectory.retrieved_passages:
            assert trajectory.verification_label is not None or trajectory.abstained

        # Step 12: Evaluate
        result = evaluate_example(example, trajectory)
        assert result.em is not None
        assert result.f1 >= 0.0
        assert result.supporting_fact_f1 >= 0.0

        evidence = extract_hotpot_evidence(trajectory)
        if evidence:
            assert ("Python", 0) in evidence

    def test_pipeline_with_config(self):
        """Test pipeline using config system."""
        config = get_hotpot_config()

        # Create minimal test setup
        passages = [
            Passage(doc_id=0, title="Test", text="Test passage for retrieval."),
        ]

        retriever = DenseRetriever(
            model_name="all-MiniLM-L6-v2",
            device=config.retrieval.embedding_device,
        )
        retriever.build_index(passages, batch_size=config.retrieval.embedding_batch_size)

        actions = ReActActions(
            retriever=retriever,
            config=config.retrieval,
        )

        llm_client = DummyLLM()
        react_loop = ReActLoop(
            llm_client=llm_client,
            actions=actions,
            max_steps=config.agent.max_steps,
            task_type=config.agent.task_type,
        )

        trajectory = react_loop.run("Test question?")
        assert trajectory.total_steps <= config.agent.max_steps


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

