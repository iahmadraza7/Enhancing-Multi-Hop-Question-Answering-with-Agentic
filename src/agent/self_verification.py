"""
Self-verification layer for reducing hallucinations and uncertainty.

Checks if answers are supported by evidence and determines confidence.
"""

import re
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Optional

from src.agent.prompt_templates import render_verification_prompt
from src.llm.llm_base import LLMClient


class VerificationLabel(str, Enum):
    """Verification labels."""

    SUPPORTS = "SUPPORTS"
    REFUTES = "REFUTES"
    INSUFFICIENT = "INSUFFICIENT"
    ACCEPT = "ACCEPT"
    ABSTAIN = "ABSTAIN"


@dataclass
class VerificationResult:
    """Result of verification."""

    label: VerificationLabel
    confidence: float
    reasoning: str
    evidence_used: List[str]


class SelfVerifier:
    """Verifies if an answer is supported by evidence."""

    def __init__(
        self,
        llm_generate: Callable[[str, int], str],
        confidence_threshold: float = 0.7,
        label_mapping: Optional[dict] = None,
    ):
        """
        Initialize verifier.

        Args:
            llm_generate: Function that takes (prompt, max_tokens) and returns text.
            confidence_threshold: Threshold below which to abstain.
            label_mapping: Custom mapping from LLM output to VerificationLabel.
        """
        self.llm_generate = llm_generate
        self.confidence_threshold = confidence_threshold

        # Default mapping for HotpotQA-style verification
        self.label_mapping = label_mapping or {
            "supports": VerificationLabel.SUPPORTS,
            "refutes": VerificationLabel.REFUTES,
            "insufficient": VerificationLabel.INSUFFICIENT,
            "not enough": VerificationLabel.INSUFFICIENT,
        }

    def verify(
        self,
        question: str,
        answer: str,
        evidence_snippets: List[str],
        task_type: str = "hotpot",
    ) -> VerificationResult:
        """
        Verify if answer is supported by evidence.

        Args:
            question: The question or claim.
            answer: The proposed answer.
            evidence_snippets: List of evidence passages.
            task_type: "hotpot" or "fever" for slightly different verification.

        Returns:
            VerificationResult with label, confidence, and reasoning.
        """
        if not evidence_snippets:
            return VerificationResult(
                label=VerificationLabel.ABSTAIN,
                confidence=0.0,
                reasoning="No evidence provided for verification.",
                evidence_used=[],
            )

        # Render verification prompt
        prompt = render_verification_prompt(
            question=question,
            answer=answer,
            evidence_snippets=evidence_snippets,
            include_few_shot=True,
        )

        # Get LLM response
        try:
            llm_output = self.llm_generate(prompt, max_tokens=256)
        except Exception as e:
            return VerificationResult(
                label=VerificationLabel.ABSTAIN,
                confidence=0.0,
                reasoning=f"Error during verification: {str(e)}",
                evidence_used=evidence_snippets,
            )

        # Parse output
        label, confidence, reasoning = self._parse_verification_output(llm_output)

        return VerificationResult(
            label=label,
            confidence=confidence,
            reasoning=reasoning,
            evidence_used=evidence_snippets,
        )

    def _parse_verification_output(
        self, output: str
    ) -> tuple[VerificationLabel, float, str]:
        """
        Parse verifier LLM output.

        Expected format:
        Verdict: <SUPPORTS|REFUTES|INSUFFICIENT>
        Confidence: <0.0-1.0>
        Reasoning: <explanation>

        Args:
            output: Raw LLM output.

        Returns:
            Tuple of (label, confidence, reasoning).
        """
        output_lower = output.lower()

        # Parse verdict
        label = VerificationLabel.INSUFFICIENT  # Default
        for key, value in self.label_mapping.items():
            if key in output_lower:
                label = value
                break

        # Parse confidence
        confidence = 0.5  # Default
        conf_match = re.search(r"confidence[:\s]+([0-9.]+)", output_lower)
        if conf_match:
            try:
                confidence = float(conf_match.group(1))
                confidence = max(0.0, min(1.0, confidence))  # Clamp to [0, 1]
            except ValueError:
                pass

        # Parse reasoning
        reasoning = output.strip()
        reasoning_match = re.search(
            r"reasoning[:\s]+(.+?)(?:\n|$)", output, re.IGNORECASE
        )
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()

        return label, confidence, reasoning

    def should_abstain(self, result: VerificationResult) -> bool:
        """
        Determine if we should abstain based on verification result.

        Args:
            result: VerificationResult from verify().

        Returns:
            True if confidence is below threshold or label indicates insufficiency.
        """
        if result.label in [VerificationLabel.INSUFFICIENT, VerificationLabel.ABSTAIN]:
            return True

        if result.confidence < self.confidence_threshold:
            return True

        return False


class ChainOfThoughtVerifier:
    """
    Extended verifier with chain-of-thought reasoning for more complex verification.

    This verifier breaks down verification into multiple reasoning steps.
    """

    def __init__(
        self,
        llm_generate: Callable[[str, int], str],
        confidence_threshold: float = 0.7,
    ):
        """
        Initialize chain-of-thought verifier.

        Args:
            llm_generate: LLM generation function.
            confidence_threshold: Confidence threshold for abstention.
        """
        self.llm_generate = llm_generate
        self.confidence_threshold = confidence_threshold

    def verify(
        self,
        question: str,
        answer: str,
        evidence_snippets: List[str],
    ) -> VerificationResult:
        """
        Verify with chain-of-thought reasoning.

        Args:
            question: The question or claim.
            answer: The proposed answer.
            evidence_snippets: List of evidence passages.

        Returns:
            VerificationResult.
        """
        # For now, use the same approach as SelfVerifier
        # This could be extended with explicit reasoning steps
        verifier = SelfVerifier(
            self.llm_generate,
            confidence_threshold=self.confidence_threshold,
        )
        return verifier.verify(question, answer, evidence_snippets, task_type="hotpot")


def create_default_verifier(
    llm_generate: Callable[[str, int], str],
    confidence_threshold: float = 0.7,
    chain_of_thought: bool = False,
) -> SelfVerifier:
    """
    Factory function to create a verifier.

    Args:
        llm_generate: LLM generation function.
        confidence_threshold: Confidence threshold.
        chain_of_thought: Whether to use chain-of-thought verifier.

    Returns:
        Verifier instance.
    """
    if chain_of_thought:
        return ChainOfThoughtVerifier(llm_generate, confidence_threshold)
    else:
        return SelfVerifier(llm_generate, confidence_threshold)

