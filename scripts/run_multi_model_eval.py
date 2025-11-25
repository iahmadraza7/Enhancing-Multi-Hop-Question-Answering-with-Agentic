"""
Script to run HotpotQA evaluation with multiple LLM models for comparison.

This allows comparing performance across different models (Groq, Ollama models).
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agent.actions import ReActActions
from src.agent.react_loop import ReActLoop
from src.agent.self_verification import SelfVerifier
from src.data.hotpot_loader import load_hotpot_dev_distractor, load_hotpot_dev_fullwiki
from src.eval.eval_hotpot import evaluate_dataset, print_hotpot_results
from src.llm.llm_factory import build_policy_llm, build_query_rewriter_llm, build_verifier_llm
from src.retrieval.dense_index_faiss import DenseRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.utils.cache_utils import TrajectoryCache
from src.utils.config import ensure_paths_exist, get_hotpot_config
from src.utils.device_utils import get_device, print_device_info
from src.utils.logging_utils import save_hotpot_results


def run_evaluation_for_model(
    model_name: str,
    backend: str,
    config,
    dataset,
    dataset_name: str,
    max_examples: int = None,
    use_reranker: bool = True,
    use_verification: bool = True,
    cache_dir: str = None,
    allow_dummy: bool = False,
) -> Dict:
    """
    Run evaluation for a single model.

    Args:
        model_name: Model name (e.g., "llama3.2:3b", "llama-3.1-8b-instant")
        backend: Backend type ("ollama", "groq", etc.)
        config: SystemConfig
        dataset: List of examples
        max_examples: Maximum number of examples to evaluate
        use_reranker: Whether to use reranker
        use_verification: Whether to use self-verification

    Returns:
        Dictionary with results
    """
    print(f"\n{'='*80}")
    print(f"Evaluating with: {backend} / {model_name}")
    print(f"{'='*80}\n")

    # Override config for this model
    config.llm.policy_backend = backend
    config.llm.policy_model = model_name
    config.retrieval.use_reranker = use_reranker
    config.agent.use_verification = use_verification

    # Limit dataset if needed
    eval_dataset = dataset[:max_examples] if max_examples else dataset

    # Build components
    print_device_info()
    ensure_paths_exist(config)
    if getattr(config.retrieval, "use_colbert", False):
        raise NotImplementedError("ColBERT retrieval is not supported in this release.")

    # Build retrieval components
    retriever = DenseRetriever(
        model_name=config.retrieval.embedding_model,
        device=config.retrieval.embedding_device,
    )
    retriever.load_index(
        index_path=config.data.faiss_index_path,
        passages_path=config.data.wiki_passages_path,
    )

    reranker = None
    if use_reranker:
        reranker = CrossEncoderReranker(
            model_name=config.retrieval.reranker_model,
            device=config.retrieval.reranker_device,
        )

    # Build LLM clients
    try:
        policy_llm = build_policy_llm(config)
    except Exception as e:
        if not allow_dummy:
            raise RuntimeError(
                f"Failed to initialize policy LLM for {backend}/{model_name}: {e}"
            ) from e
        from src.llm import DummyLLM

        print(
            f"[WARN] {backend}/{model_name}: policy LLM failed ({e}); using DummyLLM due to --allow-dummy."
        )
        policy_llm = DummyLLM()

    query_rewriter_llm = None
    if config.retrieval.use_query_rewriter:
        try:
            query_rewriter_llm = build_query_rewriter_llm(config)
        except Exception as e:
            if allow_dummy:
                from src.llm import DummyLLM

                print(
                    f"[WARN] Query rewriter LLM failed for {backend}/{model_name} ({e}); using DummyLLM due to --allow-dummy."
                )
                query_rewriter_llm = DummyLLM()
            else:
                print(
                    f"[WARN] Query rewriter LLM unavailable for {backend}/{model_name} ({e}). Disabling query rewriting."
                )
                config.retrieval.use_query_rewriter = False

    verifier_llm = None
    if use_verification:
        try:
            verifier_llm = build_verifier_llm(config)
        except Exception as e:
            if not allow_dummy:
                raise RuntimeError(
                    f"Failed to initialize verifier LLM for {backend}/{model_name}: {e}"
                ) from e
            from src.llm import DummyLLM

            print(
                f"[WARN] {backend}/{model_name}: verifier LLM failed ({e}); using DummyLLM due to --allow-dummy."
            )
            verifier_llm = DummyLLM()

    # Build actions and agent
    actions = ReActActions(
        retriever=retriever,
        reranker=reranker,
        query_rewriter=query_rewriter_llm,
        config=config.retrieval,
    )

    verifier = None
    if use_verification and verifier_llm is not None:
        verifier = SelfVerifier(
            llm_generate=verifier_llm.generate,
            confidence_threshold=config.agent.verification_confidence_threshold,
        )

    react_loop = ReActLoop(
        llm_client=policy_llm,
        actions=actions,
        verifier=verifier,
        config=config.agent,
    )

    trajectory_cache = TrajectoryCache(cache_dir) if cache_dir else None

    # Run evaluation
    results, metrics = evaluate_dataset(
        dataset=eval_dataset,
        react_loop=react_loop,
        max_examples=max_examples,
        save_trajectories=config.evaluation.save_trajectories,
        trajectory_cache=trajectory_cache,
    )

    # Print results
    print_hotpot_results(metrics)

    return {
        "model": model_name,
        "backend": backend,
        "results": results,
        "metrics": metrics,
        "dataset": dataset_name,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run HotpotQA evaluation with multiple LLM models"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=[
            "groq:llama-3.1-8b-instant",
            "ollama:llama3.2:3b",
            "ollama:mistral:7b",
            "ollama:phi3:mini",
            "ollama:gemma2:2b",
        ],
        help="List of models in format 'backend:model_name' (e.g., 'ollama:llama3.2:3b')",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["distractor", "fullwiki"],
        default="distractor",
        help="Which dev set to use",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=10,
        help="Maximum number of examples to evaluate per model",
    )
    parser.add_argument(
        "--use-reranker",
        action="store_true",
        default=True,
        help="Use reranker",
    )
    parser.add_argument(
        "--no-reranker",
        dest="use_reranker",
        action="store_false",
        help="Disable reranker",
    )
    parser.add_argument(
        "--use-verification",
        action="store_true",
        default=True,
        help="Use self-verification",
    )
    parser.add_argument(
        "--no-verification",
        dest="use_verification",
        action="store_false",
        help="Disable self-verification",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/multi_model_comparison",
        help="Output directory for results",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="outputs/cache",
        help="Directory to store trajectory cache",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable trajectory caching",
    )
    parser.add_argument(
        "--allow-dummy",
        action="store_true",
        help="Allow falling back to DummyLLM (debug only)",
    )

    args = parser.parse_args()

    # Load config
    config = get_hotpot_config()

    # Load dataset
    print(f"\nLoading HotpotQA {args.dataset} dataset...")
    if args.dataset == "distractor":
        dataset = load_hotpot_dev_distractor(config.data.hotpot_dev_distractor_path)
    else:
        dataset = load_hotpot_dev_fullwiki(config.data.hotpot_dev_fullwiki_path)
    print(f"Loaded {len(dataset)} examples")

    # Parse model specifications
    model_specs = []
    for model_spec in args.models:
        if ":" in model_spec:
            backend, model_name = model_spec.split(":", 1)
            model_specs.append((backend, model_name))
        else:
            # Default to ollama if no backend specified
            model_specs.append(("ollama", model_spec))

    # Run evaluations for each model
    all_results = []
    for backend, model_name in model_specs:
        try:
            model_safe = model_name.replace(":", "_").replace("/", "_")
            cache_dir = None
            if not args.no_cache:
                cache_dir = (
                    Path(args.cache_dir)
                    / f"{backend}_{model_safe}"
                    / args.dataset
                )

            result = run_evaluation_for_model(
                model_name=model_name,
                backend=backend,
                config=config,
                dataset=dataset,
                dataset_name=args.dataset,
                max_examples=args.max_examples,
                use_reranker=args.use_reranker,
                use_verification=args.use_verification,
                cache_dir=str(cache_dir) if cache_dir else None,
                allow_dummy=args.allow_dummy,
            )
            all_results.append(result)
        except Exception as e:
            print(f"\n[ERROR] Error evaluating {backend}/{model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Save comparison results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save individual results
    for result in all_results:
        model_safe = result["model"].replace(":", "_").replace("/", "_")
        model_output_dir = (
            output_dir / f"{result['backend']}_{model_safe}" / result["dataset"]
        )
        save_hotpot_results(result["results"], result["metrics"], str(model_output_dir))

    # Save summary comparison
    summary = {
        "models": [
            {
                "backend": r["backend"],
                "model": r["model"],
                "dataset": r["dataset"],
                "num_examples": r["metrics"].num_examples,
                "em": r["metrics"].em,
                "f1": r["metrics"].f1,
                "supporting_fact_f1": r["metrics"].supporting_fact_f1,
            }
            for r in all_results
        ]
    }

    summary_file = output_dir / "comparison_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    # Print comparison table
    print(f"\n{'='*80}")
    print("MODEL COMPARISON SUMMARY")
    print(f"{'='*80}\n")
    print(f"{'Model':<30} {'EM':<10} {'F1':<10} {'Supp F1':<10}")
    print("-" * 80)
    for r in all_results:
        model_str = f"{r['backend']}/{r['model']} ({r['dataset']})"
        print(
            f"{model_str:<30} "
            f"{r['metrics'].em:<10.3f} "
            f"{r['metrics'].f1:<10.3f} "
            f"{r['metrics'].supporting_fact_f1:<10.3f}"
        )
    print(f"\nResults saved to: {output_dir}")
    print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()

