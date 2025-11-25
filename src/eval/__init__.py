"""
Evaluation modules for HotpotQA and FEVER datasets.
"""

from .evidence_extraction import (
    extract_fever_evidence,
    extract_hotpot_evidence,
    get_top_evidence_passages,
)
from .eval_fever import (
    FEVERMetrics,
    FEVEREvaluationResult,
    evaluate_dataset as evaluate_fever_dataset,
    evaluate_example as evaluate_fever_example,
    print_example_results as print_fever_example_results,
    print_fever_results,
)
from .eval_hotpot import (
    HotpotEvaluationResult,
    HotpotMetrics,
    evaluate_dataset,
    evaluate_example,
    print_example_results,
    print_hotpot_results,
)
from .metrics import (
    evidence_f1,
    evidence_precision,
    evidence_recall,
    exact_match,
    f1_score,
    label_accuracy,
    normalize_answer,
    supporting_fact_f1,
    supporting_fact_precision,
    supporting_fact_recall,
)

__all__ = [
    # Metrics
    "normalize_answer",
    "exact_match",
    "f1_score",
    "supporting_fact_recall",
    "supporting_fact_precision",
    "supporting_fact_f1",
    "label_accuracy",
    "evidence_recall",
    "evidence_precision",
    "evidence_f1",
    # HotpotQA Evaluation
    "HotpotEvaluationResult",
    "HotpotMetrics",
    "evaluate_example",
    "evaluate_dataset",
    "print_hotpot_results",
    "print_example_results",
    # FEVER Evaluation
    "FEVEREvaluationResult",
    "FEVERMetrics",
    "evaluate_fever_example",
    "evaluate_fever_dataset",
    "print_fever_results",
    "print_fever_example_results",
    # Evidence Extraction
    "extract_hotpot_evidence",
    "extract_fever_evidence",
    "get_top_evidence_passages",
]

