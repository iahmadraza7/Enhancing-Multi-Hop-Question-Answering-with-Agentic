"""
Tests for self-verification module.
"""

from src.agent.self_verification import (
    SelfVerifier,
    VerificationLabel,
    VerificationResult,
    create_default_verifier,
)


def mock_llm_generate(prompt: str, max_tokens: int = 256) -> str:
    """Mock LLM for verification."""
    if "SUPPORTS" in prompt or "supports" in prompt.lower():
        return """Verdict: SUPPORTS
Confidence: 0.85
Reasoning: The evidence clearly supports the answer.
"""
    elif "REFUTES" in prompt or "refutes" in prompt.lower():
        return """Verdict: REFUTES
Confidence: 0.90
Reasoning: The evidence contradicts the answer.
"""
    else:
        return """Verdict: INSUFFICIENT
Confidence: 0.30
Reasoning: Not enough evidence to verify.
"""


class TestSelfVerifier:
    """Test self-verification module."""

    def test_verifier_initialization(self):
        """Test SelfVerifier initialization."""
        verifier = SelfVerifier(
            llm_generate=mock_llm_generate,
            confidence_threshold=0.7,
        )
        assert verifier.confidence_threshold == 0.7
        assert verifier.llm_generate is not None

    def test_verification_result(self):
        """Test VerificationResult."""
        result = VerificationResult(
            label=VerificationLabel.SUPPORTS,
            confidence=0.85,
            reasoning="Test reasoning",
            evidence_used=["Evidence 1"],
        )
        assert result.label == VerificationLabel.SUPPORTS
        assert result.confidence == 0.85
        assert len(result.evidence_used) == 1

    def test_verify_with_evidence(self):
        """Test verification with evidence."""
        verifier = SelfVerifier(
            llm_generate=mock_llm_generate,
            confidence_threshold=0.7,
        )

        result = verifier.verify(
            question="What is Python?",
            answer="A programming language",
            evidence_snippets=["Python is a high-level programming language."],
        )

        assert isinstance(result, VerificationResult)
        assert result.confidence >= 0.0
        assert result.confidence <= 1.0
        assert len(result.reasoning) > 0

    def test_verify_without_evidence(self):
        """Test verification without evidence (should abstain)."""
        verifier = SelfVerifier(
            llm_generate=mock_llm_generate,
            confidence_threshold=0.7,
        )

        result = verifier.verify(
            question="Test?",
            answer="Test answer",
            evidence_snippets=[],
        )

        assert result.label == VerificationLabel.ABSTAIN
        assert result.confidence == 0.0

    def test_should_abstain(self):
        """Test abstention logic."""
        verifier = SelfVerifier(
            llm_generate=mock_llm_generate,
            confidence_threshold=0.7,
        )

        # Low confidence should abstain
        low_conf_result = VerificationResult(
            label=VerificationLabel.SUPPORTS,
            confidence=0.5,
            reasoning="Test",
            evidence_used=[],
        )
        assert verifier.should_abstain(low_conf_result) is True

        # High confidence should not abstain
        high_conf_result = VerificationResult(
            label=VerificationLabel.SUPPORTS,
            confidence=0.9,
            reasoning="Test",
            evidence_used=[],
        )
        assert verifier.should_abstain(high_conf_result) is False

        # INSUFFICIENT should abstain
        insufficient_result = VerificationResult(
            label=VerificationLabel.INSUFFICIENT,
            confidence=0.8,
            reasoning="Test",
            evidence_used=[],
        )
        assert verifier.should_abstain(insufficient_result) is True

    def test_create_default_verifier(self):
        """Test factory function."""
        verifier = create_default_verifier(
            llm_generate=mock_llm_generate,
            confidence_threshold=0.7,
            chain_of_thought=False,
        )
        assert isinstance(verifier, SelfVerifier)

    def test_verification_label_enum(self):
        """Test VerificationLabel enum."""
        assert VerificationLabel.SUPPORTS.value == "SUPPORTS"
        assert VerificationLabel.REFUTES.value == "REFUTES"
        assert VerificationLabel.INSUFFICIENT.value == "INSUFFICIENT"
        assert VerificationLabel.ABSTAIN.value == "ABSTAIN"


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])

