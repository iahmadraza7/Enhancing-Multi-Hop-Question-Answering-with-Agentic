"""
Tests for data loading modules.
"""

import json
import tempfile
from pathlib import Path

import pytest

from src.data.fever_loader import (
    FEVERDataset,
    FEVERExample,
    FEVERLabel,
    get_fever_statistics,
    load_fever,
)
from src.data.hotpot_loader import (
    HotpotDataset,
    HotpotExample,
    load_hotpot_any,
    load_hotpot_dev_distractor,
    load_hotpot_train,
)
from src.data.wiki_corpus_builder import (
    Passage,
    WikiCorpusBuilder,
    load_corpus_from_jsonl,
    load_corpus_from_parquet,
)


class TestHotpotLoader:
    """Test HotpotQA data loader."""

    def test_load_hotpot_train(self):
        """Test loading HotpotQA training data."""
        # Create a minimal test JSON file
        test_data = [
            {
                "_id": "test_1",
                "question": "What is the capital of France?",
                "answer": "Paris",
                "supporting_facts": [["France", 0], ["Paris", 1]],
                "context": [
                    ["France", ["France is a country in Europe.", "Paris is the capital."]],
                ],
            }
        ]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(test_data, f)
            temp_path = f.name

        try:
            dataset = load_hotpot_train(temp_path)
            assert len(dataset) == 1
            example = dataset[0]
            assert example.id == "test_1"
            assert example.question == "What is the capital of France?"
            assert example.answer == "Paris"
            assert len(example.supporting_facts) == 2
            assert len(example.context) == 1
            assert example.context[0].title == "France"
        finally:
            Path(temp_path).unlink()

    def test_hotpot_example_structure(self):
        """Test HotpotExample dataclass structure."""
        example = HotpotExample(
            id="test",
            question="Test question?",
            answer="Test answer",
            supporting_facts=[("Title", 0)],
            context=[],
        )
        assert example.id == "test"
        assert example.question == "Test question?"
        assert example.answer == "Test answer"
        assert len(example.supporting_facts) == 1


class TestFeverLoader:
    """Test FEVER data loader."""

    def test_load_fever(self):
        """Test loading FEVER dataset."""
        test_data = [
            {
                "id": 1,
                "claim": "Python is a programming language.",
                "label": "SUPPORTS",
                "evidence": [
                    [
                        ["Python", "Python (programming language)", 0, "Python is a high-level programming language."]
                    ]
                ],
            }
        ]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for item in test_data:
                f.write(json.dumps(item) + "\n")
            temp_path = f.name

        try:
            dataset = load_fever(temp_path)
            assert len(dataset) == 1
            example = dataset[0]
            assert example.id == "1"
            assert example.claim == "Python is a programming language."
            assert example.label == FEVERLabel.SUPPORTS
            assert len(example.evidence) > 0
        finally:
            Path(temp_path).unlink()

    def test_fever_label_enum(self):
        """Test FEVERLabel enum."""
        assert FEVERLabel.SUPPORTS.value == "SUPPORTS"
        assert FEVERLabel.REFUTES.value == "REFUTES"
        assert FEVERLabel.NOT_ENOUGH_INFO.value == "NOT ENOUGH INFO"

    def test_get_fever_statistics(self):
        """Test FEVER statistics computation."""
        examples = [
            FEVERExample(id="1", claim="Test 1", label=FEVERLabel.SUPPORTS),
            FEVERExample(id="2", claim="Test 2", label=FEVERLabel.REFUTES),
            FEVERExample(id="3", claim="Test 3", label=FEVERLabel.SUPPORTS),
        ]
        dataset = FEVERDataset(examples)
        stats = get_fever_statistics(dataset)
        assert stats["total"] == 3
        assert stats["SUPPORTS"] == 2
        assert stats["REFUTES"] == 1


class TestWikiCorpusBuilder:
    """Test Wikipedia corpus builder."""

    def test_passage_creation(self):
        """Test Passage dataclass."""
        passage = Passage(doc_id=1, title="Test", text="Test text")
        assert passage.doc_id == 1
        assert passage.title == "Test"
        assert passage.text == "Test text"
        assert "doc_id" in passage.to_dict()

    def test_corpus_builder(self):
        """Test WikiCorpusBuilder."""
        builder = WikiCorpusBuilder()
        assert len(builder.get_passages()) == 0

        # Create a test example
        from src.data.hotpot_loader import HotpotContext, HotpotExample

        example = HotpotExample(
            id="test",
            question="Test?",
            context=[
                HotpotContext(title="Title1", sentences=["Sentence 1.", "Sentence 2."]),
            ],
        )

        builder.add_example(example, join_sentences=True)
        passages = builder.get_passages()
        assert len(passages) == 2
        assert passages[0].title == "Title1"
        assert passages[0].sentence_idx == 0
        assert passages[0].text == "Sentence 1."
        assert passages[1].sentence_idx == 1

    def test_corpus_statistics(self):
        """Test corpus statistics."""
        builder = WikiCorpusBuilder()
        from src.data.hotpot_loader import HotpotContext, HotpotExample

        example = HotpotExample(
            id="test",
            question="Test?",
            context=[HotpotContext(title="Title1", sentences=["Test sentence."])],
        )
        builder.add_example(example)
        stats = builder.get_statistics()
        assert stats["total_passages"] == 1
        assert stats["unique_titles"] == 1
        assert stats["avg_text_length"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

