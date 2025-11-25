"""
Gemini LLM client implementation.

Uses Google's Gemini API for text generation.
"""

import os
import time
from typing import List, Optional

try:
    import google.generativeai as genai
except ImportError:
    genai = None


class GeminiLLM:
    """Gemini LLM client using Google's Gemini API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-1.5-flash",
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        """
        Initialize Gemini LLM client.

        Args:
            api_key: Gemini API key. If None, reads from GEMINI_API_KEY env var.
            model: Gemini model identifier (e.g., "gemini-1.5-flash", "gemini-1.5-pro").
            max_retries: Maximum number of retries on rate limit errors.
            retry_delay: Initial delay between retries (exponential backoff).
        """
        if genai is None:
            raise ImportError(
                "google-generativeai library not installed. Install with: pip install google-generativeai"
            )

        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Set environment variable or pass api_key."
            )

        self.model_name = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        # Configure Gemini
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        stop_sequences: Optional[List[str]] = None,
    ) -> str:
        """
        Generate text using Gemini API.

        Args:
            prompt: Input prompt text.
            max_tokens: Maximum tokens to generate (Gemini uses max_output_tokens).
            temperature: Sampling temperature (0.0-2.0).
            stop_sequences: List of strings that stop generation when encountered.

        Returns:
            Generated text string.

        Raises:
            Exception: If API call fails after retries.
        """
        generation_config = {
            "max_output_tokens": max_tokens,
            "temperature": temperature,
        }

        for attempt in range(self.max_retries):
            try:
                response = self.model.generate_content(
                    prompt,
                    generation_config=generation_config,
                )

                # Extract text from response
                if response.text:
                    text = response.text.strip()
                    
                    return text
                else:
                    return ""

            except Exception as e:
                error_str = str(e).lower()
                # Check if it's a rate limit error
                if "rate limit" in error_str or "429" in error_str or "quota" in error_str:
                    if attempt < self.max_retries - 1:
                        delay = self.retry_delay * (2 ** attempt)
                        time.sleep(delay)
                        continue
                # For other errors or final retry, raise
                raise

        return ""  # Should not reach here

