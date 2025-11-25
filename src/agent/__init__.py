"""
ReAct agent implementation with actions, loops, and self-verification.
"""

from .actions import (
    LookupResult,
    ReActActions,
    SearchResult,
    format_lookup_results_for_display,
    format_passages_for_display,
    parse_action_string,
)
from .prompt_templates import (
    get_react_few_shot,
    get_react_system_prompt,
    render_react_prompt,
    render_verification_prompt,
)
from .react_loop import ReActLoop, ReActStep, ReActTrajectory
from .self_verification import (
    ChainOfThoughtVerifier,
    SelfVerifier,
    VerificationLabel,
    VerificationResult,
    create_default_verifier,
)

# Re-export LLM types for convenience
from src.llm import ClaudeLLM, DummyLLM
from src.llm.llm_base import LLMClient

__all__ = [
    # Actions
    "ReActActions",
    "SearchResult",
    "LookupResult",
    "parse_action_string",
    "format_passages_for_display",
    "format_lookup_results_for_display",
    # Prompt Templates
    "get_react_system_prompt",
    "get_react_few_shot",
    "render_react_prompt",
    "render_verification_prompt",
    # ReAct Loop
    "ReActLoop",
    "ReActStep",
    "ReActTrajectory",
    # Self Verification
    "SelfVerifier",
    "ChainOfThoughtVerifier",
    "VerificationLabel",
    "VerificationResult",
    "create_default_verifier",
    # LLM (re-exported for convenience)
    "LLMClient",  # Protocol from llm_base
    "ClaudeLLM",
    "DummyLLM",
]

