"""
Script to build Wikipedia index from HotpotQA training data.

Constructs dense retrieval index for efficient passage retrieval.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.hotpot_loader import load_hotpot_train
from src.data.wiki_corpus_builder import WikiCorpusBuilder
from src.retrieval.dense_index_faiss import DenseRetriever
from src.utils.config import ensure_paths_exist, get_default_config
from src.utils.device_utils import get_device, print_device_info


def main():
    parser = argparse.ArgumentParser(description="Build Wikipedia index from HotpotQA data")
    parser.add_argument(
        "--train-path",
        type=str,
        default="dataset/hotpot_train_v1.1.json",
        help="Path to HotpotQA training file",
    )
    parser.add_argument(
        "--corpus-output",
        type=str,
        default="indices/wiki_passages.parquet",
        help="Path to save corpus",
    )
    parser.add_argument(
        "--index-output",
        type=str,
        default="indices/faiss_index.bin",
        help="Path to save FAISS index",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="multi-qa-mpnet-base-dot-v1",
        help="Sentence-transformers model for embeddings",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for embeddings (cpu or cuda). Auto-detects GPU if not specified.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Maximum examples to process (for testing)",
    )
    args = parser.parse_args()

    # Load and configure config
    config = get_default_config()
    
    # Override with CLI args
    if args.train_path:
        config.data.hotpot_train_path = args.train_path
    if args.corpus_output:
        config.data.wiki_passages_path = args.corpus_output
    if args.index_output:
        config.data.faiss_index_path = args.index_output
    if args.embedding_model:
        config.retrieval.embedding_model = args.embedding_model
    if args.device:
        config.retrieval.embedding_device = args.device
    else:
        # Auto-detect GPU if not specified
        detected_device = get_device()
        config.retrieval.embedding_device = detected_device
        print(f"Auto-detected device: {detected_device}")

    ensure_paths_exist(config)
    if getattr(config.retrieval, "use_colbert", False):
        raise NotImplementedError("ColBERT retrieval is not supported in this release.")

    print("=" * 80)
    print("Building Wikipedia Index from HotpotQA")
    print("=" * 80)

    # Load training data
    print(f"\nLoading training data from {config.data.hotpot_train_path}...")
    dataset = load_hotpot_train(config.data.hotpot_train_path)
    print(f"Loaded {len(dataset)} examples")

    # Build corpus
    print("\nBuilding corpus from contexts...")
    corpus_builder = WikiCorpusBuilder()
    corpus_builder.add_dataset(
        dataset,
        join_sentences=config.data.join_sentences,
        max_examples=args.max_examples,
    )

    passages = corpus_builder.get_passages()
    print(f"Built corpus with {len(passages)} passages")

    stats = corpus_builder.get_statistics()
    print(f"Corpus statistics:")
    print(f"  Total passages: {stats['total_passages']}")
    print(f"  Unique titles: {stats['unique_titles']}")
    print(f"  Avg text length: {stats['avg_text_length']:.1f}")

    # Save corpus
    print(f"\nSaving corpus to {config.data.wiki_passages_path}...")
    corpus_builder.save_to_parquet(config.data.wiki_passages_path)

    # Build dense index
    print(f"\nBuilding dense index with {config.retrieval.embedding_model}...")
    retriever = DenseRetriever(
        model_name=config.retrieval.embedding_model,
        device=config.retrieval.embedding_device,
    )
    retriever.build_index(passages, batch_size=config.retrieval.embedding_batch_size)

    retriever_stats = retriever.get_stats()
    print(f"Dense index statistics:")
    print(f"  Embedding model: {retriever_stats['model_name']}")
    print(f"  Embedding dimension: {retriever_stats['embedding_dim']}")
    print(f"  Number of passages: {retriever_stats['num_passages']}")

    # Save index
    print(f"\nSaving index to {config.data.faiss_index_path}...")
    retriever.save_index(
        index_path=config.data.faiss_index_path,
        passages_path=config.data.wiki_passages_path,
    )

    print("\n" + "=" * 80)
    print("Index building complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()

