"""
Ollama LLM client for local model inference.
"""

import json
import logging
from typing import List, Optional

import requests

logger = logging.getLogger(__name__)


class OllamaLLM:
    """
    LLM client using Ollama API for local inference.
    
    Supports models like llama3.2, mistral, phi3, gemma2, etc.
    """

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        timeout: int = 120,
    ):
        """
        Initialize Ollama client.

        Args:
            model: Model name (e.g., "llama3.2:3b", "mistral:7b").
            base_url: Ollama API base URL.
            timeout: Request timeout in seconds.
        """
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.api_url = f"{self.base_url}/api/generate"

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        stop_sequences: Optional[List[str]] = None,
    ) -> str:
        """
        Generate text using Ollama.

        Args:
            prompt: Input prompt.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0.0-2.0).
            stop_sequences: List of stop strings (Ollama supports max 4).

        Returns:
            Generated text.
        """
        # Prepare request payload
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,  # Get complete response
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }

        # Ollama supports stop sequences (max 4)
        if stop_sequences:
            # Limit to 4 for Ollama compatibility
            payload["options"]["stop"] = stop_sequences[:4]

        try:
            # Log first call for debugging
            if len(prompt) < 200:
                logger.info(
                    f"[Ollama API] Calling model: {self.model}, "
                    f"max_tokens: {max_tokens}, temp: {temperature}"
                )

            response = requests.post(
                self.api_url,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()

            result = response.json()
            
            # Extract generated text
            if "response" in result:
                return result["response"].strip()
            else:
                logger.warning(f"Unexpected Ollama response format: {result}")
                return ""

        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama API error: {e}")
            raise RuntimeError(f"Ollama API call failed: {e}")

    def is_available(self) -> bool:
        """
        Check if Ollama service is available.

        Returns:
            True if Ollama is running and accessible.
        """
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5,
            )
            return response.status_code == 200
        except Exception:
            return False

    def list_models(self) -> List[str]:
        """
        List available Ollama models.

        Returns:
            List of model names.
        """
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=10,
            )
            response.raise_for_status()
            data = response.json()
            return [model["name"] for model in data.get("models", [])]
        except Exception as e:
            logger.error(f"Failed to list Ollama models: {e}")
            return []

