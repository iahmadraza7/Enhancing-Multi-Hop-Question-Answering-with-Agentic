"""
HotpotQA evaluation module.

Provides functions to evaluate ReAct agent performance on multi-hop QA.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from tqdm import tqdm

from src.agent.react_loop import ReActLoop, ReActTrajectory
from src.data.hotpot_loader import HotpotDataset, HotpotExample
from src.eval.evidence_extraction import extract_hotpot_evidence
from src.eval.metrics import exact_match, f1_score, supporting_fact_f1


@dataclass
class HotpotEvaluationResult:
    """Single example evaluation result."""

    example_id: str
    question: str
    predicted_answer: str
    gold_answer: str
    em: bool
    f1: float
    supporting_fact_f1: float
    trajectory: Optional[ReActTrajectory] = None


@dataclass
class HotpotMetrics:
    """Aggregated metrics for HotpotQA evaluation."""

    em: float  # Exact match
    f1: float  # Token-level F1
    supporting_fact_f1: float  # Supporting fact F1
    num_examples: int

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "em": self.em,
            "f1": self.f1,
            "supporting_fact_f1": self.supporting_fact_f1,
            "num_examples": self.num_examples,
        }


def evaluate_example(
    example: HotpotExample,
    trajectory: ReActTrajectory,
) -> HotpotEvaluationResult:
    """
    Evaluate a single example.

    Args:
        example: HotpotExample with gold answer and supporting facts.
        trajectory: ReActTrajectory from agent.

    Returns:
        HotpotEvaluationResult with metrics.
    """
    predicted_answer = trajectory.final_answer or ""
    gold_answer = example.answer or ""

    # Compute metrics
    em = exact_match(predicted_answer, gold_answer)
    f1 = f1_score(predicted_answer, gold_answer)

    # Supporting facts: extract from trajectory
    predicted_facts = extract_hotpot_evidence(trajectory) if trajectory else set()
    gold_facts = set(example.supporting_facts)
    sf_f1 = supporting_fact_f1(predicted_facts, gold_facts)

    return HotpotEvaluationResult(
        example_id=example.id,
        question=example.question,
        predicted_answer=predicted_answer,
        gold_answer=gold_answer,
        em=em,
        f1=f1,
        supporting_fact_f1=sf_f1,
        trajectory=trajectory,
    )


def evaluate_dataset(
    dataset: HotpotDataset,
    react_loop: ReActLoop,
    max_examples: Optional[int] = None,
    save_trajectories: bool = False,
    trajectory_cache=None,
) -> Tuple[List[HotpotEvaluationResult], HotpotMetrics]:
    """
    Evaluate agent on HotpotQA dataset.

    Args:
        dataset: HotpotDataset to evaluate on.
        react_loop: ReActLoop instance to run.
        max_examples: Maximum number of examples to evaluate (for quick testing).
        save_trajectories: Whether to save full trajectories with results.

    Returns:
        Tuple of (list of results, aggregated metrics).
    """
    results = []

    n_examples = min(len(dataset), max_examples) if max_examples else len(dataset)

    for i in tqdm(range(n_examples), desc="Evaluating HotpotQA"):
        example = dataset[i]

        # Run agent (with cache reuse if provided)
        trajectory = None
        if trajectory_cache:
            trajectory = trajectory_cache.load(example.id)

        if trajectory is None:
            trajectory = react_loop.run(example.question)
            if trajectory_cache:
                trajectory_cache.save(example.id, trajectory)

        # Evaluate
        result = evaluate_example(example, trajectory)
        results.append(result)

    # Aggregate metrics
    num_results = len(results)
    if num_results > 0:
        em = sum(r.em for r in results) / num_results
        f1 = sum(r.f1 for r in results) / num_results
        sf_f1 = sum(r.supporting_fact_f1 for r in results) / num_results
    else:
        em = f1 = sf_f1 = 0.0

    metrics = HotpotMetrics(
        em=em,
        f1=f1,
        supporting_fact_f1=sf_f1,
        num_examples=num_results,
    )

    return results, metrics


def print_hotpot_results(metrics: HotpotMetrics) -> None:
    """
    Print HotpotQA evaluation results.

    Args:
        metrics: HotpotMetrics instance.
    """
    print("\n" + "=" * 60)
    print("HotpotQA Evaluation Results")
    print("=" * 60)
    print(f"Examples evaluated: {metrics.num_examples}")
    print(f"Exact Match (EM):   {metrics.em:.4f}")
    print(f"F1 Score:           {metrics.f1:.4f}")
    print(f"Supporting Fact F1: {metrics.supporting_fact_f1:.4f}")
    print("=" * 60 + "\n")


def print_example_results(
    results: List[HotpotEvaluationResult],
    num_examples: int = 5,
) -> None:
    """
    Print example-level results.

    Args:
        results: List of HotpotEvaluationResult.
        num_examples: Number of examples to print.
    """
    print("\n" + "-" * 80)
    print("Sample Results (first {} examples):".format(min(num_examples, len(results))))
    print("-" * 80)

    for result in results[:num_examples]:
        print(f"\nQuestion: {result.question}")
        print(f"Gold Answer: {result.gold_answer}")
        print(f"Predicted: {result.predicted_answer}")
        print(f"EM: {result.em}, F1: {result.f1:.4f}")
        if result.trajectory:
            print(f"Steps: {result.trajectory.total_steps}")

    print("-" * 80 + "\n")

