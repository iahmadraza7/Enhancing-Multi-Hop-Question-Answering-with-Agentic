"""
Script to run ReAct agent on FEVER dataset.

Evaluates fact verification performance with evidence retrieval.
"""

import argparse
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agent.actions import ReActActions
from src.agent.react_loop import ReActLoop
from src.agent.self_verification import SelfVerifier
from src.data.fever_loader import load_fever
from src.eval.eval_fever import (
    evaluate_dataset,
    print_example_results,
    print_fever_results,
)
from src.llm.llm_factory import (
    build_policy_llm,
    build_query_rewriter_llm,
    build_verifier_llm,
)
from src.retrieval.dense_index_faiss import DenseRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.utils.cache_utils import TrajectoryCache
from src.utils.config import ensure_paths_exist, get_fever_config
from src.utils.device_utils import get_device, print_device_info
from src.utils.logging_utils import save_fever_results


def main():
    parser = argparse.ArgumentParser(description="Run ReAct agent on FEVER dataset")
    parser.add_argument(
        "--fever-path",
        type=str,
        default="dataset/fever.jsonl",
        help="Path to FEVER JSONL file",
    )
    parser.add_argument(
        "--index-path",
        type=str,
        default="indices/faiss_index.bin",
        help="Path to FAISS index (optional)",
    )
    parser.add_argument(
        "--corpus-path",
        type=str,
        default="indices/wiki_passages.parquet",
        help="Path to passages (parquet/jsonl)",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="multi-qa-mpnet-base-dot-v1",
        help="Embedding model",
    )
    parser.add_argument(
        "--use-reranker",
        action="store_true",
        help="Use cross-encoder reranker",
    )
    parser.add_argument(
        "--use-query-rewriter",
        action="store_true",
        help="Rewrite retrieval queries with configured LLM",
    )
    parser.add_argument(
        "--query-rewriter-backend",
        type=str,
        default=None,
        help="Override query rewriter backend (groq, gemini, claude, dummy)",
    )
    parser.add_argument(
        "--query-rewriter-model",
        type=str,
        default=None,
        help="Override query rewriter model",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Maximum examples to evaluate",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/fever_dev",
        help="Directory to save results",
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
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for models (cpu or cuda). Auto-detects GPU if not specified.",
    )
    args = parser.parse_args()

    # Load and configure config
    config = get_fever_config()
    config.agent.verbose = True  # Enable verbose logging for first example
    
    # Override with CLI args
    if args.embedding_model:
        config.retrieval.embedding_model = args.embedding_model
    if args.device:
        config.retrieval.embedding_device = args.device
        config.retrieval.reranker_device = args.device
    else:
        # Auto-detect GPU if not specified
        detected_device = get_device()
        config.retrieval.embedding_device = detected_device
        config.retrieval.reranker_device = detected_device
        print(f"Auto-detected device: {detected_device}")
    if args.use_reranker:
        config.retrieval.use_reranker = True
    if args.use_query_rewriter:
        config.retrieval.use_query_rewriter = True
    if args.query_rewriter_backend:
        config.llm.query_rewriter_backend = args.query_rewriter_backend
    if args.query_rewriter_model:
        config.llm.query_rewriter_model = args.query_rewriter_model
    if args.max_examples:
        config.evaluation.max_eval_examples = args.max_examples
    if args.output_dir:
        config.evaluation.output_dir = args.output_dir
    if args.fever_path:
        config.data.fever_path = args.fever_path
    if args.index_path:
        config.data.faiss_index_path = args.index_path
    if args.corpus_path:
        config.data.wiki_passages_path = args.corpus_path

    ensure_paths_exist(config)
    if getattr(config.retrieval, "use_colbert", False):
        raise NotImplementedError("ColBERT retrieval is not supported in this release.")

    print("=" * 80)
    print("FEVER Dataset Evaluation")
    print("=" * 80)
    
    # Print device information
    print("\nDevice Configuration:")
    print_device_info()
    print()

    # Initialize LLM clients
    print("\nInitializing LLM clients...")
    try:
        # Policy LLM (for ReAct reasoning) - use Groq
        policy_llm = build_policy_llm(config)
        print(f"[OK] Policy LLM: {config.llm.policy_backend} ({config.llm.policy_model})")
    except Exception as e:
        if not args.allow_dummy:
            raise SystemExit(
                "Failed to initialize policy LLM. Provide valid credentials or run with --allow-dummy for testing."
            ) from e
        from src.llm import DummyLLM

        print(f"[WARN] Policy LLM failed ({e}); falling back to DummyLLM due to --allow-dummy.")
        policy_llm = DummyLLM()
    
    try:
        # Verifier LLM (for self-verification) - use Gemini
        verifier_llm = build_verifier_llm(config)
        print(f"[OK] Verifier LLM: {config.llm.verifier_backend} ({config.llm.verifier_model})")
    except Exception as e:
        if not args.allow_dummy:
            raise SystemExit(
                "Failed to initialize verifier LLM. Provide valid credentials or run with --allow-dummy for testing."
            ) from e
        from src.llm import DummyLLM

        print(f"[WARN] Verifier LLM failed ({e}); falling back to DummyLLM due to --allow-dummy.")
        verifier_llm = DummyLLM()

    query_rewriter_llm = None
    if config.retrieval.use_query_rewriter:
        try:
            query_rewriter_llm = build_query_rewriter_llm(config)
            print(
                f"[OK] Query Rewriter LLM: {config.llm.query_rewriter_backend} "
                f"({config.llm.query_rewriter_model})"
            )
        except Exception as e:
            if args.allow_dummy:
                from src.llm import DummyLLM

                print(
                    f"[WARN] Query rewriter LLM failed ({e}); using DummyLLM due to --allow-dummy."
                )
                query_rewriter_llm = DummyLLM()
            else:
                print(
                    f"[WARN] Failed to initialize query rewriter LLM ({e}). Disabling query rewriting."
                )
                config.retrieval.use_query_rewriter = False
                query_rewriter_llm = None

    # Load dataset
    print(f"\nLoading FEVER dataset from {config.data.fever_path}...")
    dataset = load_fever(config.data.fever_path)
    print(f"Loaded {len(dataset)} examples")

    # Load index
    print(f"\nLoading dense index from {config.data.faiss_index_path}...")
    retriever = DenseRetriever(
        model_name=config.retrieval.embedding_model,
        device=config.retrieval.embedding_device,
    )
    try:
        retriever.load_index(
            index_path=config.data.faiss_index_path,
            passages_path=config.data.wiki_passages_path,
        )
        if not retriever.passages:
            raise FileNotFoundError("Loaded index contains zero passages.")
        print(f"Loaded index with {len(retriever.passages)} passages")
    except (FileNotFoundError, OSError) as exc:
        raise SystemExit(
            "Dense index not found or invalid. Please run scripts/build_wiki_index.py "
            "before evaluating."
        ) from exc

    # Initialize reranker if requested
    reranker = None
    if config.retrieval.use_reranker:
        print("\nInitializing cross-encoder reranker...")
        reranker = CrossEncoderReranker(
            model_name=config.retrieval.reranker_model,
            device=config.retrieval.reranker_device,
        )

    # Initialize actions and loop
    print("\nInitializing ReAct agent...")
    actions = ReActActions(
        retriever=retriever,
        reranker=reranker,
        config=config.retrieval,
        query_rewriter=query_rewriter_llm,
    )

    # Initialize verifier if enabled
    verifier = None
    if config.agent.use_verification:
        print("Initializing self-verification...")
        verifier = SelfVerifier(
            llm_generate=verifier_llm.generate,
            confidence_threshold=config.agent.verification_confidence_threshold,
        )

    react_loop = ReActLoop(
        llm_client=policy_llm,
        actions=actions,
        max_steps=config.agent.max_steps,
        task_type=config.agent.task_type,
        verifier=verifier,
        config=config.agent,
    )

    # Create agent function for FEVER evaluation
    def agent_fn(claim: str):
        return react_loop.run(claim)

    # Set up cache if enabled
    trajectory_cache = None
    if not args.no_cache:
        safe_model = (
            config.llm.policy_model.replace(":", "_").replace("/", "_")
        )
        cache_dir = (
            Path(args.cache_dir)
            / f"{config.llm.policy_backend}_{safe_model}"
            / "fever"
        )
        trajectory_cache = TrajectoryCache(str(cache_dir))
        print(f"\nTrajectory cache directory: {cache_dir}")

    # Run evaluation
    print(f"\nRunning evaluation on FEVER dataset...")
    results, metrics = evaluate_dataset(
        dataset=dataset,
        agent_fn=agent_fn,
        max_examples=config.evaluation.max_eval_examples,
        save_trajectories=config.evaluation.save_trajectories,
        trajectory_cache=trajectory_cache,
    )

    # Print results
    print_fever_results(metrics)
    print_example_results(results, num_examples=3)

    # Save results
    print(f"\nSaving results to {config.evaluation.output_dir}...")
    save_fever_results(results, metrics, config.evaluation.output_dir)

    print("\n" + "=" * 80)
    print("Evaluation complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()

