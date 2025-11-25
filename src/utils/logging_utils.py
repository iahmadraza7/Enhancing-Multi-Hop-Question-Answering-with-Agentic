"""
Logging utilities for trajectories and results.

Provides functions to save and load agent trajectories in JSONL format.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from src.agent.react_loop import ReActTrajectory
    from src.eval.eval_fever import FEVEREvaluationResult, FEVERMetrics
    from src.eval.eval_hotpot import HotpotEvaluationResult, HotpotMetrics
else:
    # Import at runtime to avoid circular imports
    ReActTrajectory = None
    FEVEREvaluationResult = None
    FEVERMetrics = None
    HotpotEvaluationResult = None
    HotpotMetrics = None


def save_trajectories(
    trajectories: List["ReActTrajectory"],
    output_path: str,
) -> None:
    """
    Save trajectories to JSONL file.

    Args:
        trajectories: List of ReActTrajectory objects.
        output_path: Path to save JSONL file.
    """
    # Import at runtime to avoid circular imports
    from src.agent.react_loop import ReActTrajectory
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for trajectory in trajectories:
            f.write(json.dumps(trajectory.to_dict()) + "\n")

    print(f"Saved {len(trajectories)} trajectories to {output_path}")


def load_trajectories(file_path: str) -> List[dict]:
    """
    Load trajectories from JSONL file.

    Args:
        file_path: Path to JSONL file.

    Returns:
        List of trajectory dictionaries.
    """
    trajectories = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                trajectory = json.loads(line)
                trajectories.append(trajectory)
            except json.JSONDecodeError as e:
                print(f"Warning: skipped malformed line: {e}")

    return trajectories


def save_hotpot_results(
    results: List["HotpotEvaluationResult"],
    metrics: "HotpotMetrics",
    output_dir: str,
) -> None:
    # Import at runtime to avoid circular imports
    from src.eval.eval_hotpot import HotpotEvaluationResult, HotpotMetrics
    """
    Save HotpotQA evaluation results to files.

    Args:
        results: List of HotpotEvaluationResult.
        metrics: HotpotMetrics instance.
        output_dir: Directory to save results.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Save trajectories
    trajectories = [r.trajectory for r in results if r.trajectory]
    if trajectories:
        save_trajectories(
            trajectories,
            f"{output_dir}/trajectories.jsonl",
        )

    # Save metrics
    metrics_path = f"{output_dir}/metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics.to_dict(), f, indent=2)
    print(f"Saved metrics to {metrics_path}")

    # Save detailed results
    results_path = f"{output_dir}/results.jsonl"
    with open(results_path, "w", encoding="utf-8") as f:
        for result in results:
            result_dict = {
                "example_id": result.example_id,
                "question": result.question,
                "predicted_answer": result.predicted_answer,
                "gold_answer": result.gold_answer,
                "em": result.em,
                "f1": result.f1,
                "supporting_fact_f1": result.supporting_fact_f1,
            }
            f.write(json.dumps(result_dict) + "\n")
    print(f"Saved detailed results to {results_path}")


def save_fever_results(
    results: List["FEVEREvaluationResult"],
    metrics: "FEVERMetrics",
    output_dir: str,
) -> None:
    # Import at runtime to avoid circular imports
    from src.eval.eval_fever import FEVEREvaluationResult, FEVERMetrics
    """
    Save FEVER evaluation results to files.

    Args:
        results: List of FEVEREvaluationResult.
        metrics: FEVERMetrics instance.
        output_dir: Directory to save results.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Save trajectories
    trajectories = [r.trajectory for r in results if r.trajectory]
    if trajectories:
        save_trajectories(
            trajectories,
            f"{output_dir}/trajectories.jsonl",
        )

    # Save metrics
    metrics_path = f"{output_dir}/metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics.to_dict(), f, indent=2)
    print(f"Saved metrics to {metrics_path}")

    # Save detailed results
    results_path = f"{output_dir}/results.jsonl"
    with open(results_path, "w", encoding="utf-8") as f:
        for result in results:
            result_dict = {
                "example_id": result.example_id,
                "claim": result.claim,
                "predicted_label": result.predicted_label,
                "gold_label": result.gold_label,
                "label_correct": result.label_correct,
                "evidence_f1": result.evidence_f1,
            }
            f.write(json.dumps(result_dict) + "\n")
    print(f"Saved detailed results to {results_path}")


def format_trajectory_for_display(trajectory: "ReActTrajectory", max_lines: int = 50) -> str:
    # Import at runtime to avoid circular imports
    from src.agent.react_loop import ReActTrajectory
    """
    Format a trajectory for pretty printing.

    Args:
        trajectory: ReActTrajectory to format.
        max_lines: Maximum lines to display.

    Returns:
        Formatted string.
    """
    lines = []
    lines.append(f"Question: {trajectory.question}")
    lines.append(f"Task: {trajectory.task_type}")
    lines.append(f"Steps: {trajectory.total_steps}")
    lines.append("-" * 80)

    for step in trajectory.steps:
        lines.append(f"\n[Step {step.step_number}]")
        lines.append(f"Thought: {step.thought[:200]}")
        lines.append(f"Action:  {step.action[:200]}")
        lines.append(f"Observation: {step.observation[:200]}")

    lines.append("\n" + "-" * 80)
    lines.append(f"Final Answer: {trajectory.final_answer}")
    lines.append(f"Success: {trajectory.success}")

    result = "\n".join(lines)

    # Truncate if too long
    result_lines = result.split("\n")
    if len(result_lines) > max_lines:
        result_lines = result_lines[:max_lines]
        result_lines.append(
            f"... (truncated, {len(result_lines) - max_lines} more lines)"
        )

    return "\n".join(result_lines)



