"""
Dummy LLM implementation for testing.

Returns deterministic responses based on prompt content.
"""

from typing import List, Optional


class DummyLLM:
    """Dummy LLM that returns canned responses for testing."""

    def __init__(self, deterministic: bool = True):
        """
        Initialize dummy LLM.

        Args:
            deterministic: If True, returns consistent responses based on prompt.
        """
        self.deterministic = deterministic

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        stop_sequences: Optional[List[str]] = None,
    ) -> str:
        """
        Generate dummy response.

        Args:
            prompt: Input prompt (used to determine response type).
            max_tokens: Ignored.
            temperature: Ignored.
            stop_sequences: Ignored.

        Returns:
            Canned response based on prompt content.
        """
        # Warn if DummyLLM is being used in production
        import warnings
        warnings.warn(
            "DummyLLM is being used - this will not produce real results! "
            "Check your API keys and LLM configuration.",
            UserWarning
        )
        print("[DUMMY LLM] WARNING: Using DummyLLM - results will be fake!")
        
        prompt_lower = prompt.lower()

        # Check if this is a finish action request
        if "finish" in prompt_lower or "answer" in prompt_lower:
            if "fever" in prompt_lower or "claim" in prompt_lower:
                return """Thought: Based on the evidence I found, I can determine the label.
Action: finish[SUPPORTS]"""
            else:
                return """Thought: I have gathered enough information to answer.
Action: finish[Test Answer]"""

        # Check if this is a search request
        if "search" in prompt_lower or "information" in prompt_lower:
            return """Thought: I need to search for information about this question.
Action: search[test query]

Observation: Found relevant information.

Thought: Let me continue searching.
Action: search[more information]"""

        # Default response
        return """Thought: I need to think about this step by step.
Action: search[information]

Observation: Some relevant information was found.

Thought: Based on this information, I can provide an answer.
Action: finish[The answer is unknown without real LLM]"""

