"""
FEVER data loader module.

Loads and normalizes FEVER (Fact Extraction and VERification) datasets
into a unified schema suitable for training and evaluation of ReAct agents.
"""

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from torch.utils.data import Dataset


class FEVERLabel(str, Enum):
    """FEVER label types."""

    SUPPORTS = "SUPPORTS"
    REFUTES = "REFUTES"
    NOT_ENOUGH_INFO = "NOT ENOUGH INFO"


@dataclass
class FEVEREvidence:
    """Represents a piece of evidence in FEVER."""

    doc_id: Optional[str] = None
    title: Optional[str] = None
    evidence_id: Optional[int] = None
    sentence_text: Optional[str] = None


@dataclass
class FEVERExample:
    """Normalized FEVER example."""

    id: str
    claim: str
    label: FEVERLabel
    evidence: List[FEVEREvidence] = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.label, str):
            self.label = FEVERLabel(self.label)


class FEVERDataset(Dataset):
    """PyTorch Dataset for FEVER examples."""

    def __init__(self, examples: List[FEVERExample]):
        """
        Args:
            examples: List of FEVERExample objects.
        """
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> FEVERExample:
        return self.examples[idx]


def _parse_raw_fever(raw_item: Dict) -> FEVERExample:
    """
    Convert a raw FEVER JSON item to normalized FEVERExample.

    FEVER format typically has:
    {
        "id": int,
        "claim": str,
        "label": str,  # SUPPORTS, REFUTES, NOT ENOUGH INFO
        "evidence": List[List[...]]  # nested evidence structure
    }

    Args:
        raw_item: Raw dictionary from FEVER JSONL.

    Returns:
        FEVERExample with normalized fields.
    """
    example_id = str(raw_item.get("id", ""))
    claim = raw_item.get("claim", "")
    label_str = raw_item.get("label", "NOT ENOUGH INFO")

    # Normalize label
    try:
        label = FEVERLabel(label_str)
    except ValueError:
        label = FEVERLabel.NOT_ENOUGH_INFO

    # Parse evidence
    evidence_list = []
    raw_evidence = raw_item.get("evidence", [])

    if raw_evidence:
        # Evidence can be a list of lists (nested groups)
        # or a simple list of evidence items
        for evidence_group in raw_evidence:
            if isinstance(evidence_group, list):
                # Evidence group is nested
                for evidence_item in evidence_group:
                    if isinstance(evidence_item, (list, tuple)) and len(evidence_item) >= 2:
                        # Typically: [doc_id, title, evidence_id, sentence_text]
                        doc_id = evidence_item[0] if len(evidence_item) > 0 else None
                        title = evidence_item[1] if len(evidence_item) > 1 else None
                        evidence_id = evidence_item[2] if len(evidence_item) > 2 else None
                        sentence_text = evidence_item[3] if len(evidence_item) > 3 else None
                        evidence_list.append(
                            FEVEREvidence(
                                doc_id=doc_id,
                                title=title,
                                evidence_id=evidence_id,
                                sentence_text=sentence_text,
                            )
                        )
            elif isinstance(evidence_group, dict):
                # Evidence item is a dictionary
                evidence_list.append(
                    FEVEREvidence(
                        doc_id=evidence_group.get("doc_id"),
                        title=evidence_group.get("title"),
                        evidence_id=evidence_group.get("evidence_id"),
                        sentence_text=evidence_group.get("sentence_text"),
                    )
                )

    example = FEVERExample(
        id=example_id,
        claim=claim,
        label=label,
        evidence=evidence_list,
    )
    return example


def load_fever(file_path: str) -> FEVERDataset:
    """
    Load FEVER dataset from JSONL file.

    Args:
        file_path: Path to fever.jsonl.

    Returns:
        FEVERDataset instance.
    """
    examples = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                raw_item = json.loads(line)
                example = _parse_raw_fever(raw_item)
                examples.append(example)
            except (json.JSONDecodeError, ValueError) as e:
                print(f"Warning: skipped malformed line: {e}")
                continue

    return FEVERDataset(examples)


def load_fever_by_label(file_path: str) -> Dict[str, FEVERDataset]:
    """
    Load FEVER dataset and split by label.

    Args:
        file_path: Path to fever.jsonl.

    Returns:
        Dictionary mapping label name to FEVERDataset.
    """
    full_dataset = load_fever(file_path)

    split_examples = {
        "SUPPORTS": [],
        "REFUTES": [],
        "NOT_ENOUGH_INFO": [],
    }

    for example in full_dataset.examples:
        split_examples[example.label.value].append(example)

    return {
        label: FEVERDataset(examples)
        for label, examples in split_examples.items()
    }


def get_fever_statistics(dataset: FEVERDataset) -> Dict[str, int]:
    """
    Get label distribution statistics for a FEVER dataset.

    Args:
        dataset: FEVERDataset instance.

    Returns:
        Dictionary with label counts and total count.
    """
    stats = {
        "total": len(dataset),
        "SUPPORTS": 0,
        "REFUTES": 0,
        "NOT_ENOUGH_INFO": 0,
    }

    for example in dataset.examples:
        stats[example.label.value] += 1

    return stats

