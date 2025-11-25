"""
Factory for creating LLM clients based on configuration.
"""

import os
from typing import Optional

from src.llm.llm_base import LLMClient
from src.llm.llm_dummy import DummyLLM
from src.llm.llm_groq import GroqLLM
from src.llm.llm_gemini import GeminiLLM
from src.llm.llm_claude import ClaudeLLM
from src.llm.llm_ollama import OllamaLLM


def build_llm_client(
    backend: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> LLMClient:
    """
    Build an LLM client based on backend name.

    Args:
        backend: Backend name ("groq", "gemini", "claude", "dummy").
        model: Optional model name override.
        api_key: Optional API key override.

    Returns:
        LLMClient instance.

    Raises:
        ValueError: If backend is unknown.
    """
    backend_lower = backend.lower()

    if backend_lower == "groq" or backend_lower.startswith("groq"):
        model_name = model or "llama-3.1-8b-instant"
        return GroqLLM(api_key=api_key, model=model_name)

    elif backend_lower == "gemini" or backend_lower.startswith("gemini"):
        model_name = model or "gemini-1.5-flash"
        return GeminiLLM(api_key=api_key, model=model_name)

    elif backend_lower == "claude" or backend_lower.startswith("claude"):
        model_name = model or "claude-3-5-sonnet-20241022"
        return ClaudeLLM(api_key=api_key, model=model_name)

    elif backend_lower == "ollama" or backend_lower.startswith("ollama"):
        model_name = model or "llama3.2:3b"
        return OllamaLLM(model=model_name)

    elif backend_lower == "dummy":
        return DummyLLM()

    else:
        raise ValueError(
            f"Unknown LLM backend: {backend}. "
            f"Supported: 'groq', 'gemini', 'claude', 'ollama', 'dummy'"
        )


def build_policy_llm(config) -> LLMClient:
    """
    Build policy LLM for ReAct reasoning.

    Args:
        config: SystemConfig with llm.policy_backend and llm.policy_model.

    Returns:
        LLMClient for policy/reasoning.
    """
    return build_llm_client(
        backend=config.llm.policy_backend,
        model=config.llm.policy_model,
        api_key=getattr(config.llm, "policy_api_key", None),
    )


def build_verifier_llm(config) -> LLMClient:
    """
    Build verifier LLM for self-verification.

    Args:
        config: SystemConfig with llm.verifier_backend and llm.verifier_model.

    Returns:
        LLMClient for verification.
    """
    return build_llm_client(
        backend=config.llm.verifier_backend,
        model=config.llm.verifier_model,
        api_key=getattr(config.llm, "verifier_api_key", None),
    )


def build_query_rewriter_llm(config) -> LLMClient:
    """
    Build query rewriter LLM used for optional query expansion.

    Args:
        config: SystemConfig with query rewriter backend/model.

    Returns:
        LLMClient suitable for rewriting retrieval queries.
    """
    return build_llm_client(
        backend=config.llm.query_rewriter_backend,
        model=config.llm.query_rewriter_model,
        api_key=getattr(config.llm, "query_rewriter_api_key", None),
    )

