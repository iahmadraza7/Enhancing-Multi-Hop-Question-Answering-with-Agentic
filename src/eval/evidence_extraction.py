"""
Evidence extraction from ReAct trajectories.

Extracts supporting facts and evidence for HotpotQA and FEVER evaluation.
"""

from typing import List, Set, Tuple

from src.agent.react_loop import ReActTrajectory
from src.retrieval.dense_index_faiss import RetrievalResult


def extract_hotpot_evidence(
    trajectory: ReActTrajectory, max_evidence: int = 5
) -> Set[Tuple[str, int]]:
    """
    Extract supporting facts from HotpotQA trajectory.

    Args:
        trajectory: ReActTrajectory with retrieved passages.
        max_evidence: Maximum number of evidence items to return.

    Returns:
        Set of (title, sentence_idx) tuples representing supporting facts.
    """
    return _collect_evidence_from_passages(trajectory, max_evidence)


def extract_fever_evidence(
    trajectory: ReActTrajectory, max_evidence: int = 5
) -> Set[Tuple[str, int]]:
    """
    Extract evidence from FEVER trajectory.

    Args:
        trajectory: ReActTrajectory with retrieved passages.
        max_evidence: Maximum number of evidence items to return.

    Returns:
        Set of (title, sentence_idx) tuples representing evidence.
    """
    return _collect_evidence_from_passages(trajectory, max_evidence)


def get_top_evidence_passages(
    trajectory: ReActTrajectory, top_k: int = 5
) -> List[RetrievalResult]:
    """
    Get top evidence passages from trajectory.

    Args:
        trajectory: ReActTrajectory with retrieved passages.
        top_k: Number of top passages to return.

    Returns:
        List of top RetrievalResult objects sorted by score.
    """
    if not trajectory or not trajectory.retrieved_passages:
        return []

    # Deduplicate by (doc_id, sentence_idx)
    seen = set()
    unique_passages = []
    for passage in trajectory.retrieved_passages:
        key = (passage.doc_id, getattr(passage, "sentence_idx", None))
        if key in seen:
            continue
        seen.add(key)
        unique_passages.append(passage)

    # Sort by score (descending) and return top-k
    sorted_passages = sorted(
        unique_passages, key=lambda x: x.score, reverse=True
    )
    return sorted_passages[:top_k]


def _collect_evidence_from_passages(
    trajectory: ReActTrajectory, max_evidence: int
) -> Set[Tuple[str, int]]:
    """Helper that collects evidence tuples from retrieved passages."""
    evidence: Set[Tuple[str, int]] = set()

    if not trajectory or not trajectory.retrieved_passages:
        return evidence

    sorted_passages = sorted(
        trajectory.retrieved_passages,
        key=lambda p: getattr(p, "score", 0.0),
        reverse=True,
    )

    for passage in sorted_passages:
        title = _normalize_title(passage.title)
        sentence_idx = getattr(passage, "sentence_idx", None)
        if sentence_idx is None:
            sentence_idx = 0
        evidence.add((title, int(sentence_idx)))
        if len(evidence) >= max_evidence:
            break

    return evidence


def _normalize_title(title: str) -> str:
    """Ensure titles are comparable with dataset supporting facts."""
    if title is None:
        return ""
    return title.strip()

