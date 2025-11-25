"""
Configuration management for the ReAct multi-hop QA system.

Centralizes hyperparameters and settings.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.utils.device_utils import get_device


@dataclass
class RetrievalConfig:
    """Configuration for retrieval components."""

    # Dense retriever settings
    embedding_model: str = "multi-qa-mpnet-base-dot-v1"
    embedding_device: Optional[str] = None  # Will be set to GPU if available
    embedding_batch_size: int = 32

    # Reranker settings
    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_device: Optional[str] = None  # Will be set to GPU if available
    reranker_batch_size: int = 64

    def __post_init__(self):
        """Set default device to GPU if available."""
        if self.embedding_device is None:
            self.embedding_device = get_device()
        if self.reranker_device is None:
            self.reranker_device = get_device()

    # Search settings
    top_k_retrieval: int = 50  # Before reranking
    top_k_reranked: int = 10  # After reranking
    use_query_rewriter: bool = False  # Enable LLM-based query rewriting

    # ColBERT settings (optional)
    use_colbert: bool = False


@dataclass
class LLMConfig:
    """Configuration for LLM backends."""

    # Policy LLM (for ReAct reasoning)
    policy_backend: str = "groq"  # "groq", "gemini", "claude", "dummy"
    policy_model: str = "llama-3.1-8b-instant"  # Groq model name
    policy_api_key: Optional[str] = None
    
    # Verifier LLM (for self-verification)
    verifier_backend: str = "gemini"  # "gemini", "groq", "claude", "dummy"
    verifier_model: str = "gemini-1.5-flash"
    verifier_api_key: Optional[str] = None
    
    # Query rewriter (optional, for query expansion)
    query_rewriter_backend: str = "gemini"  # "gemini", "groq", "dummy"
    query_rewriter_model: str = "gemini-1.5-flash"
    query_rewriter_api_key: Optional[str] = None


@dataclass
class AgentConfig:
    """Configuration for ReAct agent."""

    # ReAct loop settings
    max_steps: int = 15  # Increased for better multi-hop reasoning
    task_type: str = "hotpot"  # or "fever"
    verbose: bool = False  # Enable verbose logging for debugging

    # Verification settings
    use_verification: bool = True
    verification_confidence_threshold: float = 0.7
    max_verification_retries: int = 2


@dataclass
class DataConfig:
    """Configuration for data loading and processing."""

    # Dataset paths
    dataset_dir: str = "dataset"
    hotpot_train_path: str = "dataset/hotpot_train_v1.1.json"
    hotpot_dev_distractor_path: str = "dataset/hotpot_dev_distractor_v1.json"
    hotpot_dev_fullwiki_path: str = "dataset/hotpot_dev_fullwiki_v1.json"
    hotpot_test_fullwiki_path: str = "dataset/hotpot_test_fullwiki_v1.json"
    fever_path: str = "dataset/fever.jsonl"

    # Index paths
    index_dir: str = "indices"
    wiki_passages_path: str = "indices/wiki_passages.parquet"
    faiss_index_path: str = "indices/faiss_index.bin"

    # Corpus building settings
    # When True we keep corpus at sentence-level for better evidence tracking.
    join_sentences: bool = False


@dataclass
class EvaluationConfig:
    """Configuration for evaluation."""

    # Evaluation settings
    max_eval_examples: Optional[int] = None  # None = all examples
    save_trajectories: bool = True
    output_dir: str = "outputs"

    # Metrics computation
    compute_supporting_facts: bool = True
    compute_evidence: bool = True


@dataclass
class SystemConfig:
    """Overall system configuration."""

    # Subconfigurations
    retrieval: RetrievalConfig = None
    agent: AgentConfig = None
    data: DataConfig = None
    evaluation: EvaluationConfig = None
    llm: LLMConfig = None

    # General settings
    seed: int = 42
    verbose: bool = True

    def __post_init__(self):
        """Initialize nested configs if not provided."""
        if self.retrieval is None:
            self.retrieval = RetrievalConfig()
        if self.agent is None:
            self.agent = AgentConfig()
        if self.data is None:
            self.data = DataConfig()
        if self.evaluation is None:
            self.evaluation = EvaluationConfig()
        if self.llm is None:
            self.llm = LLMConfig()


def get_default_config() -> SystemConfig:
    """
    Get default system configuration.

    Returns:
        SystemConfig with default values.
    """
    return SystemConfig()


def get_hotpot_config() -> SystemConfig:
    """
    Get configuration optimized for HotpotQA.

    Returns:
        SystemConfig tuned for HotpotQA.
    """
    config = SystemConfig()
    config.agent.task_type = "hotpot"
    config.agent.max_steps = 10
    config.data.join_sentences = True
    # Increase batch size for GPU performance
    if config.retrieval.embedding_device == "cuda":
        config.retrieval.embedding_batch_size = 64
        config.retrieval.reranker_batch_size = 128
    return config


def get_fever_config() -> SystemConfig:
    """
    Get configuration optimized for FEVER.

    Returns:
        SystemConfig tuned for FEVER.
    """
    config = SystemConfig()
    config.agent.task_type = "fever"
    config.agent.max_steps = 8
    config.data.join_sentences = True
    # Increase batch size for GPU
    if config.retrieval.embedding_device == "cuda":
        config.retrieval.embedding_batch_size = 64
        config.retrieval.reranker_batch_size = 128
    return config


def get_debug_config() -> SystemConfig:
    """
    Get configuration for debugging (smaller models, fewer steps).

    Returns:
        SystemConfig for debugging.
    """
    config = SystemConfig()
    config.agent.max_steps = 3
    config.evaluation.max_eval_examples = 5
    config.retrieval.top_k_retrieval = 5
    config.retrieval.top_k_reranked = 3
    config.verbose = True
    return config


def ensure_paths_exist(config: SystemConfig) -> None:
    """
    Ensure all required directories exist.

    Args:
        config: SystemConfig instance.
    """
    Path(config.data.dataset_dir).mkdir(parents=True, exist_ok=True)
    Path(config.data.index_dir).mkdir(parents=True, exist_ok=True)
    Path(config.evaluation.output_dir).mkdir(parents=True, exist_ok=True)

