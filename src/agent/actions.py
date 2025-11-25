"""
ReAct action implementations: search, lookup, finish.

Each action corresponds to a concrete operation the agent can take.
"""

import re
from dataclasses import dataclass
from typing import List, Optional

from src.retrieval.dense_index_faiss import DenseRetriever, RetrievalResult
from src.retrieval.reranker import CrossEncoderReranker
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.utils.config import RetrievalConfig
    from src.llm.llm_base import LLMClient


@dataclass
class SearchResult:
    """Result of a search action."""

    query: str
    passages: List[RetrievalResult]
    num_passages: int
    rewritten_query: Optional[str] = None


@dataclass
class LookupResult:
    """Result of a lookup action."""

    search_text: str
    matches: List[str]
    num_matches: int


class ReActActions:
    """Container for ReAct agent actions."""

    def __init__(
        self,
        retriever: DenseRetriever,
        reranker: Optional[CrossEncoderReranker] = None,
        config: Optional["RetrievalConfig"] = None,
        query_rewriter: Optional["LLMClient"] = None,
    ):
        """
        Initialize actions handler.

        Args:
            retriever: DenseRetriever instance for search.
            reranker: Optional reranker to improve retrieval quality.
            config: Optional RetrievalConfig for settings.
        """
        self.retriever = retriever
        self.reranker = reranker
        self.config = config
        self.query_rewriter = query_rewriter
        self.context_passages: List[RetrievalResult] = []

    def search(
        self,
        query: str,
        top_k: int = 10,
        use_reranker: Optional[bool] = None,
    ) -> SearchResult:
        """
        Search for passages relevant to the query.

        Args:
            query: Search query text.
            top_k: Number of top passages to retrieve.
            use_reranker: Whether to apply reranker if available. If None, uses config.

        Returns:
            SearchResult with retrieved passages.
        """
        # Use config if available
        if self.config:
            top_k_retrieval = self.config.top_k_retrieval
            top_k_reranked = self.config.top_k_reranked
            use_reranker_flag = (
                use_reranker if use_reranker is not None else self.config.use_reranker
            )
        else:
            top_k_retrieval = top_k * 2
            top_k_reranked = top_k
            use_reranker_flag = (
                use_reranker if use_reranker is not None else True
            )

        # Optionally rewrite query for better retrieval
        rewritten_query = None
        final_query = query
        rewritten_query = self._maybe_rewrite_query(query)
        if rewritten_query:
            final_query = rewritten_query

        # Retrieve candidate passages
        candidates = self.retriever.search(final_query, top_k=top_k_retrieval)

        # Handle empty results
        if not candidates:
            return SearchResult(
                query=query,
                passages=[],
                num_passages=0,
            )

        # Optionally rerank
        if use_reranker_flag and self.reranker is not None:
            passages = self.reranker.rerank(final_query, candidates, top_k=top_k_reranked)
        else:
            passages = candidates[:top_k_reranked]

        # Store for lookup operations
        self._cache_passages(passages)

        return SearchResult(
            query=query,
            rewritten_query=rewritten_query,
            passages=passages,
            num_passages=len(passages),
        )

    def lookup(self, search_text: str, case_insensitive: bool = True) -> LookupResult:
        """
        Look for specific text in previously retrieved passages.

        Args:
            search_text: Text to search for.
            case_insensitive: Whether to do case-insensitive matching.

        Returns:
            LookupResult with matching passages.
        """
        matches = []

        for passage in self.context_passages:
            text = passage.text
            if case_insensitive:
                text = text.lower()
                search_lower = search_text.lower()
            else:
                search_lower = search_text

            if search_lower in text:
                matches.append(passage.text)

        return LookupResult(
            search_text=search_text,
            matches=matches,
            num_matches=len(matches),
        )

    def clear_context(self) -> None:
        """Clear the stored context passages."""
        self.context_passages = []

    def get_evidence_passages(self, top_k: int = 10) -> List[RetrievalResult]:
        """
        Get top evidence passages from context.

        Args:
            top_k: Number of top passages to return.

        Returns:
            List of unique RetrievalResult objects sorted by score.
        """
        if not self.context_passages:
            return []

        # Get unique passages by doc_id, sorted by score
        seen = set()
        unique_passages = []
        for p in self.context_passages:
            key = (p.doc_id, getattr(p, "sentence_idx", None))
            if key not in seen:
                seen.add(key)
                unique_passages.append(p)

        # Sort by score (descending) and return top-k
        sorted_passages = sorted(
            unique_passages, key=lambda x: x.score, reverse=True
        )
        return sorted_passages[:top_k]

    def _maybe_rewrite_query(self, query: str) -> Optional[str]:
        """
        Optionally rewrite a search query using the configured LLM.

        Args:
            query: Original query string.

        Returns:
            Rewritten query if rewriting occurred, otherwise None.
        """
        if not self.query_rewriter:
            return None
        if self.config and not getattr(self.config, "use_query_rewriter", False):
            return None

        prompt = (
            "Rewrite the following search query to be concise and retrieval-friendly. "
            "Only return the rewritten query text.\n"
            f"Query: {query}"
        )
        try:
            rewritten = self.query_rewriter.generate(
                prompt=prompt,
                max_tokens=64,
                temperature=0.0,
            ).strip()
        except Exception:
            return None

        if not rewritten or rewritten.lower() == query.lower():
            return None
        return rewritten

    def _cache_passages(self, passages: List[RetrievalResult]) -> None:
        """Store retrieved passages while avoiding duplicates."""
        seen = {
            (p.doc_id, getattr(p, "sentence_idx", None)) for p in self.context_passages
        }
        for passage in passages:
            key = (passage.doc_id, getattr(passage, "sentence_idx", None))
            if key in seen:
                continue
            self.context_passages.append(passage)
            seen.add(key)


def parse_action_string(action_str: str) -> tuple[str, str]:
    """
    Parse an action string into (action_type, action_arg).

    Expected formats:
    - search[query text]
    - lookup[text to find]
    - finish[answer text]

    Args:
        action_str: Action string from LLM output.

    Returns:
        Tuple of (action_type, action_arg).

    Raises:
        ValueError: If action format is invalid.
    """
    action_str = (action_str or "").strip()
    if action_str.lower().startswith("action:"):
        action_str = action_str.split(":", 1)[1].strip()

    # Match pattern: action[content], allowing for multiline arguments
    match = re.match(r"^\s*(\w+)\s*\[(.*)\]\s*$", action_str, re.DOTALL)
    if not match:
        bracket_match = re.search(r"(search|lookup|finish)\s*\[(.*)\]", action_str, re.IGNORECASE | re.DOTALL)
        if not bracket_match:
            raise ValueError(f"Invalid action format: {action_str}")
        match = bracket_match

    action_type = match.group(1).lower()
    action_arg = match.group(2).strip()

    if action_type not in ["search", "lookup", "finish"]:
        raise ValueError(f"Unknown action type: {action_type}")

    return action_type, action_arg


def format_passages_for_display(
    passages: List[RetrievalResult], max_length: int = 500
) -> str:
    """
    Format passages for display in ReAct observation.

    Args:
        passages: List of RetrievalResult objects.
        max_length: Maximum length of each passage in output.

    Returns:
        Formatted string for observation.
    """
    if not passages:
        return "No relevant information found."

    lines = []
    for i, passage in enumerate(passages, 1):
        title = passage.title
        text = passage.text[:max_length]
        if len(passage.text) > max_length:
            text += "..."
        lines.append(f"[{i}] {title}: {text}")

    return "\n".join(lines)


def format_lookup_results_for_display(matches: List[str], max_results: int = 3) -> str:
    """
    Format lookup results for display.

    Args:
        matches: List of matching text snippets.
        max_results: Maximum number of results to display.

    Returns:
        Formatted string for observation.
    """
    if not matches:
        return "No matches found."

    lines = ["Found matches:"]
    for i, match in enumerate(matches[:max_results], 1):
        text = match[:300]
        if len(match) > 300:
            text += "..."
        lines.append(f"  {i}. {text}")

    if len(matches) > max_results:
        lines.append(f"  ... and {len(matches) - max_results} more matches")

    return "\n".join(lines)

