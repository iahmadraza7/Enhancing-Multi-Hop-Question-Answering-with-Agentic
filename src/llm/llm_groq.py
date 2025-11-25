"""
Groq LLM client implementation.

Uses Groq API for fast inference with LLaMA models.
"""

import os
import time
from typing import List, Optional

try:
    from groq import Groq
except ImportError:
    Groq = None


class GroqLLM:
    """Groq LLM client using Groq API for fast inference."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "llama-3.1-8b-instant",
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        """
        Initialize Groq LLM client.

        Args:
            api_key: Groq API key. If None, reads from GROQ_API_KEY env var.
            model: Groq model identifier (e.g., "llama-3.1-8b-instant", "llama-3.1-70b-versatile", "mixtral-8x7b-32768").
            max_retries: Maximum number of retries on rate limit errors.
            retry_delay: Initial delay between retries (exponential backoff).
        """
        if Groq is None:
            raise ImportError(
                "groq library not installed. Install with: pip install groq"
            )

        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Set environment variable or pass api_key."
            )

        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.client = Groq(api_key=self.api_key)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        stop_sequences: Optional[List[str]] = None,
    ) -> str:
        """
        Generate text using Groq API.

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
        
        # Groq API limitation: stop must be max 4 items
        if stop_sequences and len(stop_sequences) > 4:
            stop_sequences = stop_sequences[:4]

        for attempt in range(self.max_retries):
            try:
                # Log API call (first call only, to verify we're using Groq)
                if attempt == 0 and len(prompt) < 200:  # Only log short prompts to avoid spam
                    print(f"[Groq API] Calling model: {self.model}, max_tokens: {max_tokens}, temp: {temperature}")
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stop=stop_sequences if stop_sequences else None,
                )

                # Extract text from response
                if response.choices and len(response.choices) > 0:
                    content = response.choices[0].message.content.strip()
                    # Verify we got real content (not empty or dummy)
                    if not content:
                        print("[Groq API] WARNING: Received empty response")
                    return content
                else:
                    print("[Groq API] WARNING: No choices in response")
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

