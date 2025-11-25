"""
FEVER evaluation module.

Provides functions to evaluate ReAct agent performance on fact verification.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from tqdm import tqdm

from src.agent.react_loop import ReActTrajectory
from src.data.fever_loader import FEVERDataset, FEVERExample, FEVERLabel
from src.eval.evidence_extraction import extract_fever_evidence
from src.eval.metrics import evidence_f1, label_accuracy


@dataclass
class FEVEREvaluationResult:
    """Single example evaluation result."""

    example_id: str
    claim: str
    predicted_label: str
    gold_label: str
    label_correct: bool
    evidence_f1: float
    trajectory: Optional[ReActTrajectory] = None


@dataclass
class FEVERMetrics:
    """Aggregated metrics for FEVER evaluation."""

    label_accuracy: float  # Accuracy of SUPPORTS/REFUTES/NEI
    evidence_f1: float  # F1 for evidence recall/precision
    num_examples: int
    label_distribution: Dict[str, int] = None  # Count by label

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        result = {
            "label_accuracy": self.label_accuracy,
            "evidence_f1": self.evidence_f1,
            "num_examples": self.num_examples,
        }
        if self.label_distribution:
            result["label_distribution"] = self.label_distribution
        return result


def evaluate_example(
    example: FEVERExample,
    trajectory: ReActTrajectory,
) -> FEVEREvaluationResult:
    """
    Evaluate a single FEVER example.

    Args:
        example: FEVERExample with gold label and evidence.
        trajectory: ReActTrajectory from agent.

    Returns:
        FEVEREvaluationResult with metrics.
    """
    predicted_label = trajectory.final_answer or "NOT ENOUGH INFO"
    gold_label = example.label.value

    # Compute label accuracy
    label_correct = predicted_label.upper().strip() == gold_label.upper().strip()

    # Evidence F1: extract from trajectory
    predicted_evidence = (
        extract_fever_evidence(trajectory) if trajectory else set()
    )
    gold_evidence = set()
    if example.evidence:
        for evidence_item in example.evidence:
            if evidence_item.title and evidence_item.evidence_id is not None:
                gold_evidence.add((evidence_item.title, evidence_item.evidence_id))

    ev_f1 = evidence_f1(predicted_evidence, gold_evidence)

    return FEVEREvaluationResult(
        example_id=example.id,
        claim=example.claim,
        predicted_label=predicted_label,
        gold_label=gold_label,
        label_correct=label_correct,
        evidence_f1=ev_f1,
        trajectory=trajectory,
    )


def evaluate_dataset(
    dataset: FEVERDataset,
    agent_fn,  # Function that takes claim and returns prediction
    max_examples: Optional[int] = None,
    save_trajectories: bool = False,
    trajectory_cache=None,
) -> Tuple[List[FEVEREvaluationResult], FEVERMetrics]:
    """
    Evaluate agent on FEVER dataset.

    Args:
        dataset: FEVERDataset to evaluate on.
        agent_fn: Function that takes (claim: str) and returns prediction string.
        max_examples: Maximum number of examples to evaluate.
        save_trajectories: Whether to save trajectories.

    Returns:
        Tuple of (list of results, aggregated metrics).
    """
    results = []

    n_examples = min(len(dataset), max_examples) if max_examples else len(dataset)

    for i in tqdm(range(n_examples), desc="Evaluating FEVER"):
        example = dataset[i]

        trajectory = None
        if trajectory_cache:
            trajectory = trajectory_cache.load(example.id)

        if trajectory is None:
            # Run agent (agent_fn should return a trajectory or prediction)
            prediction = agent_fn(example.claim)

            # If agent returns a trajectory, use it; otherwise wrap prediction
            if isinstance(prediction, ReActTrajectory):
                trajectory = prediction
                if trajectory_cache:
                    trajectory_cache.save(example.id, trajectory)
            else:
                # Wrap string prediction into trajectory
                trajectory = ReActTrajectory(
                    question=example.claim,
                    task_type="fever",
                    final_answer=str(prediction),
                    success=True,
                )

        # Evaluate
        result = evaluate_example(example, trajectory)
        results.append(result)

    # Aggregate metrics
    num_results = len(results)
    if num_results > 0:
        label_acc = sum(r.label_correct for r in results) / num_results
        ev_f1 = sum(r.evidence_f1 for r in results) / num_results
    else:
        label_acc = ev_f1 = 0.0

    # Compute label distribution
    label_dist = {}
    for result in results:
        label = result.gold_label
        label_dist[label] = label_dist.get(label, 0) + 1

    metrics = FEVERMetrics(
        label_accuracy=label_acc,
        evidence_f1=ev_f1,
        num_examples=num_results,
        label_distribution=label_dist,
    )

    return results, metrics


def print_fever_results(metrics: FEVERMetrics) -> None:
    """
    Print FEVER evaluation results.

    Args:
        metrics: FEVERMetrics instance.
    """
    print("\n" + "=" * 60)
    print("FEVER Evaluation Results")
    print("=" * 60)
    print(f"Examples evaluated: {metrics.num_examples}")
    print(f"Label Accuracy:     {metrics.label_accuracy:.4f}")
    print(f"Evidence F1:        {metrics.evidence_f1:.4f}")

    if metrics.label_distribution:
        print("\nLabel Distribution:")
        for label, count in metrics.label_distribution.items():
            pct = (count / metrics.num_examples) * 100
            print(f"  {label:20s}: {count:4d} ({pct:5.1f}%)")

    print("=" * 60 + "\n")


def print_example_results(
    results: List[FEVEREvaluationResult],
    num_examples: int = 5,
) -> None:
    """
    Print example-level results.

    Args:
        results: List of FEVEREvaluationResult.
        num_examples: Number of examples to print.
    """
    print("\n" + "-" * 80)
    print("Sample Results (first {} examples):".format(min(num_examples, len(results))))
    print("-" * 80)

    for result in results[:num_examples]:
        print(f"\nClaim: {result.claim}")
        print(f"Gold Label: {result.gold_label}")
        print(f"Predicted:  {result.predicted_label}")
        print(f"Correct: {result.label_correct}, Evidence F1: {result.evidence_f1:.4f}")
        if result.trajectory:
            print(f"Steps: {result.trajectory.total_steps}")

    print("-" * 80 + "\n")

