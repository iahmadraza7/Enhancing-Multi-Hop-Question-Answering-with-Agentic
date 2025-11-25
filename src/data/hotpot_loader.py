"""
HotpotQA data loader module.

Loads and normalizes HotpotQA datasets (train, dev_distractor, dev_fullwiki, test_fullwiki)
into a unified schema suitable for training and evaluation of ReAct agents.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from torch.utils.data import Dataset


@dataclass
class HotpotContext:
    """Represents a single context (document) in HotpotQA."""

    title: str
    sentences: List[str]


@dataclass
class HotpotExample:
    """Normalized HotpotQA example."""

    id: str
    question: str
    answer: Optional[str] = None
    supporting_facts: List[Tuple[str, int]] = None  # List of (title, sentence_idx)
    context: List[HotpotContext] = None
    level: Optional[str] = None  # 'easy', 'medium', 'hard'

    def __post_init__(self):
        if self.supporting_facts is None:
            self.supporting_facts = []
        if self.context is None:
            self.context = []


class HotpotDataset(Dataset):
    """PyTorch Dataset for HotpotQA examples."""

    def __init__(self, examples: List[HotpotExample]):
        """
        Args:
            examples: List of HotpotExample objects.
        """
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> HotpotExample:
        return self.examples[idx]


class HotpotTrainDataset(HotpotDataset):
    """Dataset for HotpotQA training split."""

    pass


class HotpotDevDistractorDataset(HotpotDataset):
    """Dataset for HotpotQA dev-distractor split."""

    pass


class HotpotDevFullWikiDataset(HotpotDataset):
    """Dataset for HotpotQA dev-fullwiki split."""

    pass


class HotpotTestFullWikiDataset(HotpotDataset):
    """Dataset for HotpotQA test-fullwiki split."""

    pass


def _parse_raw_hotpot(raw_item: Dict) -> HotpotExample:
    """
    Convert a raw HotpotQA JSON item to normalized HotpotExample.

    Args:
        raw_item: Raw dictionary from HotpotQA JSON.

    Returns:
        HotpotExample with normalized fields.
    """
    # Extract context
    context = []
    if "context" in raw_item:
        for title, sentences in raw_item["context"]:
            context.append(HotpotContext(title=title, sentences=sentences))

    # Supporting facts may be a list of [title, sentence_idx]
    supporting_facts = []
    if "supporting_facts" in raw_item:
        supporting_facts = [tuple(sf) for sf in raw_item["supporting_facts"]]

    # ID handling: use "_id" or "id" or generate one
    example_id = raw_item.get("_id", raw_item.get("id", ""))

    example = HotpotExample(
        id=example_id,
        question=raw_item.get("question", ""),
        answer=raw_item.get("answer", None),
        supporting_facts=supporting_facts,
        context=context,
        level=raw_item.get("level", None),
    )
    return example


def load_hotpot_train(file_path: str) -> HotpotTrainDataset:
    """
    Load HotpotQA training set.

    Args:
        file_path: Path to hotpot_train_v1.1.json.

    Returns:
        HotpotTrainDataset instance.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        raw_items = json.load(f)

    examples = [_parse_raw_hotpot(item) for item in raw_items]
    return HotpotTrainDataset(examples)


def load_hotpot_dev_distractor(file_path: str) -> HotpotDevDistractorDataset:
    """
    Load HotpotQA dev-distractor set.

    Args:
        file_path: Path to hotpot_dev_distractor_v1.json.

    Returns:
        HotpotDevDistractorDataset instance.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        raw_items = json.load(f)

    examples = [_parse_raw_hotpot(item) for item in raw_items]
    return HotpotDevDistractorDataset(examples)


def load_hotpot_dev_fullwiki(file_path: str) -> HotpotDevFullWikiDataset:
    """
    Load HotpotQA dev-fullwiki set (large context approximation).

    Args:
        file_path: Path to hotpot_dev_fullwiki_v1.json.

    Returns:
        HotpotDevFullWikiDataset instance.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        raw_items = json.load(f)

    examples = [_parse_raw_hotpot(item) for item in raw_items]
    return HotpotDevFullWikiDataset(examples)


def load_hotpot_test_fullwiki(file_path: str) -> HotpotTestFullWikiDataset:
    """
    Load HotpotQA test-fullwiki set (no answers/supporting facts).

    Args:
        file_path: Path to hotpot_test_fullwiki_v1.json.

    Returns:
        HotpotTestFullWikiDataset instance.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        raw_items = json.load(f)

    examples = [_parse_raw_hotpot(item) for item in raw_items]
    return HotpotTestFullWikiDataset(examples)


def load_hotpot_any(file_path: str) -> HotpotDataset:
    """
    Load any HotpotQA split automatically.

    Attempts to detect the split type based on filename.

    Args:
        file_path: Path to HotpotQA JSON file.

    Returns:
        Appropriate HotpotDataset subclass instance.
    """
    file_name = Path(file_path).name.lower()

    if "train" in file_name:
        return load_hotpot_train(file_path)
    elif "distractor" in file_name:
        return load_hotpot_dev_distractor(file_path)
    elif "fullwiki" in file_name:
        if "test" in file_name:
            return load_hotpot_test_fullwiki(file_path)
        else:
            return load_hotpot_dev_fullwiki(file_path)
    else:
        # Default to generic dataset
        with open(file_path, "r", encoding="utf-8") as f:
            raw_items = json.load(f)
        examples = [_parse_raw_hotpot(item) for item in raw_items]
        return HotpotDataset(examples)

