"""
LLM integration modules for ReAct agent.

Provides abstract interface and implementations for various LLM providers.
"""

from typing import TYPE_CHECKING

from .llm_claude import ClaudeLLM
from .llm_dummy import DummyLLM
from .llm_groq import GroqLLM
from .llm_gemini import GeminiLLM

if TYPE_CHECKING:
    from .llm_base import LLMClient

# For runtime, export the concrete implementations
__all__ = [
    "ClaudeLLM",
    "DummyLLM",
    "GroqLLM",
    "GeminiLLM",
]

# Protocol can be imported explicitly: from src.llm.llm_base import LLMClient

