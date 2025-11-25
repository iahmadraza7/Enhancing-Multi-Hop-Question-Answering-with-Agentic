"""
Evaluation metrics for QA and fact verification tasks.
"""

import re
from typing import List, Set, Tuple


def normalize_answer(answer: str) -> str:
    """
    Normalize answer text for comparison.

    Performs lowercasing, punctuation removal, whitespace normalization.

    Args:
        answer: Answer string.

    Returns:
        Normalized answer.
    """
    # Lowercase
    answer = answer.lower()

    # Remove punctuation
    answer = re.sub(r"[^a-z0-9\s]", "", answer)

    # Normalize whitespace
    answer = re.sub(r"\s+", " ", answer).strip()

    return answer


def exact_match(prediction: str, reference: str) -> bool:
    """
    Check if prediction exactly matches reference (after normalization).

    Args:
        prediction: Predicted answer.
        reference: Reference (gold) answer.

    Returns:
        True if they match, False otherwise.
    """
    return normalize_answer(prediction) == normalize_answer(reference)


def f1_score(prediction: str, reference: str) -> float:
    """
    Calculate F1 score between prediction and reference (token-level).

    Args:
        prediction: Predicted answer.
        reference: Reference (gold) answer.

    Returns:
        F1 score between 0 and 1.
    """
    pred_tokens = set(normalize_answer(prediction).split())
    ref_tokens = set(normalize_answer(reference).split())

    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    common = pred_tokens & ref_tokens

    if not common:
        return 0.0

    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(ref_tokens)
    f1 = 2 * (precision * recall) / (precision + recall)

    return f1


def supporting_fact_recall(
    predicted_facts: Set[Tuple[str, int]],
    gold_facts: Set[Tuple[str, int]],
) -> float:
    """
    Calculate recall for supporting facts (title-level or exact).

    Args:
        predicted_facts: Set of predicted supporting facts as (title, sent_idx).
        gold_facts: Set of gold supporting facts.

    Returns:
        Recall score (0 to 1).
    """
    if not gold_facts:
        return 1.0 if not predicted_facts else 0.0

    if not predicted_facts:
        return 0.0

    correct = predicted_facts & gold_facts
    return len(correct) / len(gold_facts)


def supporting_fact_precision(
    predicted_facts: Set[Tuple[str, int]],
    gold_facts: Set[Tuple[str, int]],
) -> float:
    """
    Calculate precision for supporting facts.

    Args:
        predicted_facts: Set of predicted supporting facts.
        gold_facts: Set of gold supporting facts.

    Returns:
        Precision score (0 to 1).
    """
    if not predicted_facts:
        return 1.0 if not gold_facts else 0.0

    correct = predicted_facts & gold_facts
    return len(correct) / len(predicted_facts)


def supporting_fact_f1(
    predicted_facts: Set[Tuple[str, int]],
    gold_facts: Set[Tuple[str, int]],
) -> float:
    """
    Calculate F1 score for supporting facts.

    Args:
        predicted_facts: Set of predicted supporting facts.
        gold_facts: Set of gold supporting facts.

    Returns:
        F1 score (0 to 1).
    """
    precision = supporting_fact_precision(predicted_facts, gold_facts)
    recall = supporting_fact_recall(predicted_facts, gold_facts)

    if precision + recall == 0:
        return 0.0

    return 2 * (precision * recall) / (precision + recall)


def label_accuracy(predictions: List[str], references: List[str]) -> float:
    """
    Calculate accuracy for label predictions (e.g., SUPPORTS/REFUTES/NOT ENOUGH INFO).

    Args:
        predictions: List of predicted labels.
        references: List of reference (gold) labels.

    Returns:
        Accuracy (0 to 1).
    """
    if len(predictions) != len(references):
        raise ValueError("Predictions and references must have same length")

    if len(predictions) == 0:
        return 0.0

    correct = sum(
        normalize_answer(p) == normalize_answer(r)
        for p, r in zip(predictions, references)
    )

    return correct / len(predictions)


def evidence_recall(
    predicted_evidence: Set[Tuple[str, int]],
    gold_evidence: Set[Tuple[str, int]],
) -> float:
    """
    Calculate recall for evidence (FEVER-style).

    Args:
        predicted_evidence: Set of predicted evidence items.
        gold_evidence: Set of gold evidence items.

    Returns:
        Recall score (0 to 1).
    """
    if not gold_evidence:
        return 1.0

    if not predicted_evidence:
        return 0.0

    correct = predicted_evidence & gold_evidence
    return len(correct) / len(gold_evidence)


def evidence_precision(
    predicted_evidence: Set[Tuple[str, int]],
    gold_evidence: Set[Tuple[str, int]],
) -> float:
    """
    Calculate precision for evidence.

    Args:
        predicted_evidence: Set of predicted evidence items.
        gold_evidence: Set of gold evidence items.

    Returns:
        Precision score (0 to 1).
    """
    if not predicted_evidence:
        return 1.0

    correct = predicted_evidence & gold_evidence
    return len(correct) / len(predicted_evidence)


def evidence_f1(
    predicted_evidence: Set[Tuple[str, int]],
    gold_evidence: Set[Tuple[str, int]],
) -> float:
    """
    Calculate F1 score for evidence.

    Args:
        predicted_evidence: Set of predicted evidence items.
        gold_evidence: Set of gold evidence items.

    Returns:
        F1 score (0 to 1).
    """
    precision = evidence_precision(predicted_evidence, gold_evidence)
    recall = evidence_recall(predicted_evidence, gold_evidence)

    if precision + recall == 0:
        return 0.0

    return 2 * (precision * recall) / (precision + recall)

