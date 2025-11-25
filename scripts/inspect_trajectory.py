"""
Script to inspect a single trajectory in detail for debugging.

This helps diagnose issues with:
- LLM output format
- Retrieval quality
- Action parsing
- Final answers
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agent.actions import ReActActions
from src.agent.react_loop import ReActLoop
from src.agent.self_verification import SelfVerifier
from src.data.fever_loader import load_fever
from src.data.hotpot_loader import load_hotpot_dev_distractor, load_hotpot_dev_fullwiki
from src.llm.llm_factory import build_policy_llm, build_verifier_llm
from src.retrieval.dense_index_faiss import DenseRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.utils.config import ensure_paths_exist, get_fever_config, get_hotpot_config
from src.utils.device_utils import get_device


def print_trajectory_details(trajectory, example=None):
    """Print detailed trajectory information."""
    print("\n" + "=" * 100)
    print("TRAJECTORY INSPECTION")
    print("=" * 100)
    
    print(f"\nQuestion/Claim: {trajectory.question}")
    print(f"Task Type: {trajectory.task_type}")
    print(f"Total Steps: {trajectory.total_steps}")
    print(f"Success: {trajectory.success}")
    print(f"Final Answer: {trajectory.final_answer}")
    
    if example:
        if hasattr(example, "answer"):
            print(f"Gold Answer: {example.answer}")
        if hasattr(example, "label"):
            print(f"Gold Label: {example.label.value}")
    
    print(f"\nVerification:")
    print(f"  Label: {trajectory.verification_label}")
    print(f"  Confidence: {trajectory.verification_confidence}")
    print(f"  Abstained: {trajectory.abstained}")
    
    print(f"\nRetrieved Passages: {len(trajectory.retrieved_passages)}")
    for i, passage in enumerate(trajectory.retrieved_passages[:5], 1):
        print(f"\n  [{i}] Title: {passage.title}")
        print(f"      Score: {passage.score:.4f}")
        print(f"      Sentence Index: {getattr(passage, 'sentence_idx', 'N/A')}")
        print(f"      Text: {passage.text[:200]}...")
    
    print("\n" + "-" * 100)
    print("STEP-BY-STEP BREAKDOWN")
    print("-" * 100)
    
    for step in trajectory.steps:
        print(f"\n[Step {step.step_number}]")
        print(f"Thought: {step.thought}")
        print(f"Action: {step.action}")
        print(f"Action Type: {step.action_type}")
        print(f"Observation: {step.observation[:300]}..." if len(step.observation) > 300 else f"Observation: {step.observation}")
    
    print("\n" + "=" * 100)


def test_retrieval_quality(retriever, query: str, top_k: int = 10):
    """Test retrieval quality for a query."""
    print(f"\n{'='*100}")
    print(f"TESTING RETRIEVAL QUALITY")
    print(f"{'='*100}")
    print(f"Query: {query}")
    print(f"Top-K: {top_k}\n")
    
    results = retriever.search(query, top_k=top_k)
    
    if not results:
        print("❌ NO RESULTS RETURNED")
        return False
    
    print(f"✅ Retrieved {len(results)} passages:\n")
    for i, result in enumerate(results, 1):
        print(f"[{i}] Title: {result.title}")
        print(f"    Score: {result.score:.4f}")
        print(f"    Text: {result.text[:150]}...")
        print()
    
    return True


def main():
    parser = argparse.ArgumentParser(description="Inspect a single trajectory in detail")
    parser.add_argument(
        "--task",
        type=str,
        choices=["hotpot", "fever"],
        required=True,
        help="Task type",
    )
    parser.add_argument(
        "--example-idx",
        type=int,
        default=0,
        help="Example index to inspect (default: 0)",
    )
    parser.add_argument(
        "--index-path",
        type=str,
        default="indices/faiss_index.bin",
        help="Path to FAISS index",
    )
    parser.add_argument(
        "--corpus-path",
        type=str,
        default="indices/wiki_passages.parquet",
        help="Path to passages",
    )
    parser.add_argument(
        "--test-retrieval",
        type=str,
        default=None,
        help="Test retrieval with a specific query (optional)",
    )
    parser.add_argument(
        "--allow-dummy",
        action="store_true",
        help="Allow falling back to DummyLLM (debug only)",
    )
    args = parser.parse_args()
    
    # Load config
    if args.task == "hotpot":
        config = get_hotpot_config()
        config.data.faiss_index_path = args.index_path
        config.data.wiki_passages_path = args.corpus_path
        config.agent.verbose = True  # Enable verbose logging
    else:
        config = get_fever_config()
        config.data.faiss_index_path = args.index_path
        config.data.wiki_passages_path = args.corpus_path
        config.agent.verbose = True
    
    ensure_paths_exist(config)
    
    print("=" * 100)
    print(f"Inspecting {args.task.upper()} Trajectory")
    print("=" * 100)
    
    # Initialize LLM
    print("\nInitializing LLM...")
    try:
        policy_llm = build_policy_llm(config)
        print(f"✅ Policy LLM: {config.llm.policy_backend} ({config.llm.policy_model})")
        # Test LLM is actually working
        test_response = policy_llm.generate("Say 'LLM is working' if you can read this.", max_tokens=20)
        print(f"✅ LLM Test Response: {test_response[:100]}")
        if "dummy" in test_response.lower() or "test answer" in test_response.lower():
            print("⚠️  WARNING: LLM might be using dummy responses!")
    except Exception as e:
        if not args.allow_dummy:
            raise SystemExit(
                "Failed to initialize policy LLM. Provide valid credentials or rerun with --allow-dummy."
            ) from e
        from src.llm import DummyLLM

        print(f"⚠️  Policy LLM failed ({e}); using DummyLLM due to --allow-dummy.")
        policy_llm = DummyLLM()
    
    # Load dataset
    print(f"\nLoading {args.task} dataset...")
    if args.task == "hotpot":
        dataset = load_hotpot_dev_distractor(config.data.hotpot_dev_distractor_path)
    else:
        dataset = load_fever(config.data.fever_path)
    
    if args.example_idx >= len(dataset):
        print(f"❌ Example index {args.example_idx} out of range (dataset has {len(dataset)} examples)")
        return
    
    example = dataset[args.example_idx]
    print(f"✅ Loaded example {args.example_idx}")
    
    if args.task == "hotpot":
        print(f"   Question: {example.question}")
        print(f"   Gold Answer: {example.answer}")
    else:
        print(f"   Claim: {example.claim}")
        print(f"   Gold Label: {example.label.value}")
    
    # Load retriever
    print(f"\nLoading retriever...")
    retriever = DenseRetriever(
        model_name=config.retrieval.embedding_model,
        device=config.retrieval.embedding_device,
    )
    try:
        retriever.load_index(
            index_path=config.data.faiss_index_path,
            passages_path=config.data.wiki_passages_path,
        )
        print(f"✅ Loaded index with {len(retriever.passages)} passages")
    except Exception as e:
        print(f"❌ Failed to load index: {e}")
        return
    
    # Test retrieval if requested
    if args.test_retrieval:
        test_retrieval_quality(retriever, args.test_retrieval)
        return
    
    # Initialize reranker
    reranker = None
    if config.retrieval.use_reranker:
        print("\nInitializing reranker...")
        reranker = CrossEncoderReranker(
            model_name=config.retrieval.reranker_model,
            device=config.retrieval.reranker_device,
        )
        print("✅ Reranker initialized")
    
    # Initialize actions and loop
    print("\nInitializing ReAct agent...")
    actions = ReActActions(
        retriever=retriever,
        reranker=reranker,
        config=config.retrieval,
    )
    
    verifier = None
    if config.agent.use_verification:
        try:
            verifier_llm = build_verifier_llm(config)
            verifier = SelfVerifier(
                llm_generate=verifier_llm.generate,
                confidence_threshold=config.agent.verification_confidence_threshold,
            )
            print("✅ Verifier initialized")
        except Exception as e:
            print(f"⚠️  Verifier failed: {e}")
    
    react_loop = ReActLoop(
        llm_client=policy_llm,
        actions=actions,
        max_steps=config.agent.max_steps,
        task_type=config.agent.task_type,
        verifier=verifier,
        config=config.agent,
    )
    
    # Run agent
    print(f"\n{'='*100}")
    print("RUNNING REACT AGENT")
    print(f"{'='*100}\n")
    
    if args.task == "hotpot":
        question = example.question
    else:
        question = example.claim
    
    trajectory = react_loop.run(question)
    
    # Print details
    print_trajectory_details(trajectory, example)
    
    # Save trajectory
    output_path = f"outputs/trajectory_inspect_{args.task}_{args.example_idx}.json"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(trajectory.to_dict(), f, indent=2)
    print(f"\n✅ Trajectory saved to {output_path}")


if __name__ == "__main__":
    main()

