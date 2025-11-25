"""
Claude LLM client implementation.

Uses Anthropic's Claude API for text generation.
"""

import os
import time
from typing import List, Optional

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None


class ClaudeLLM:
    """Claude LLM client using Anthropic API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        """
        Initialize Claude LLM client.

        Args:
            api_key: Anthropic API key. If None, reads from ANTHROPIC_API_KEY env var.
            model: Claude model identifier.
            max_retries: Maximum number of retries on rate limit errors.
            retry_delay: Initial delay between retries (exponential backoff).
        """
        if Anthropic is None:
            raise ImportError(
                "anthropic library not installed. Install with: pip install anthropic"
            )

        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not found. Set environment variable or pass api_key."
            )

        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.client = Anthropic(api_key=self.api_key)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        stop_sequences: Optional[List[str]] = None,
    ) -> str:
        """
        Generate text using Claude API.

        Args:
            prompt: Input prompt text.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0.0-2.0).
            stop_sequences: List of strings that stop generation when encountered.

        Returns:
            Generated text string.

        Raises:
            Exception: If API call fails after retries.
        """
        if stop_sequences is None:
            stop_sequences = ["\nObservation:", "\nAction:", "\nThought:"]

        for attempt in range(self.max_retries):
            try:
                # Build request parameters
                request_params = {
                    "model": self.model,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                }
                
                # Add stop_sequences if provided (some models may not support it)
                if stop_sequences:
                    request_params["stop_sequences"] = stop_sequences
                
                response = self.client.messages.create(**request_params)

                # Extract text from response
                if response.content and len(response.content) > 0:
                    text_content = response.content[0]
                    if hasattr(text_content, "text"):
                        return text_content.text
                    elif isinstance(text_content, str):
                        return text_content
                    else:
                        return str(text_content)
                else:
                    return ""

            except Exception as e:
                error_str = str(e).lower()
                # Check if it's a rate limit error
                if "rate limit" in error_str or "429" in error_str:
                    if attempt < self.max_retries - 1:
                        delay = self.retry_delay * (2 ** attempt)
                        time.sleep(delay)
                        continue
                # For other errors or final retry, raise
                raise

        return ""  # Should not reach here

