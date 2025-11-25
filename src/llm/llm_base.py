"""
Base LLM client interface using Protocol.

Defines the contract that all LLM implementations must follow.
"""

from typing import List, Optional, Protocol


class LLMClient(Protocol):
    """
    Protocol for LLM clients.

    All LLM implementations must provide a generate method with this signature.
    """

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        stop_sequences: Optional[List[str]] = None,
    ) -> str:
        """
        Generate text from a prompt.

        Args:
            prompt: Input prompt text.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0.0-2.0).
            stop_sequences: List of strings that stop generation when encountered.

        Returns:
            Generated text string.
        """
        ...

