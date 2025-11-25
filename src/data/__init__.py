"""
Data loading modules for HotpotQA and FEVER datasets.
"""

from .fever_loader import (
    FEVERDataset,
    FEVERExample,
    FEVEREvidence,
    FEVERLabel,
    get_fever_statistics,
    load_fever,
    load_fever_by_label,
)
from .hotpot_loader import (
    HotpotContext,
    HotpotDataset,
    HotpotExample,
    HotpotTrainDataset,
    HotpotDevDistractorDataset,
    HotpotDevFullWikiDataset,
    HotpotTestFullWikiDataset,
    load_hotpot_any,
    load_hotpot_dev_distractor,
    load_hotpot_dev_fullwiki,
    load_hotpot_test_fullwiki,
    load_hotpot_train,
)
from .wiki_corpus_builder import (
    Passage,
    WikiCorpusBuilder,
    load_corpus_from_jsonl,
    load_corpus_from_parquet,
)

__all__ = [
    # HotpotQA
    "HotpotContext",
    "HotpotExample",
    "HotpotDataset",
    "HotpotTrainDataset",
    "HotpotDevDistractorDataset",
    "HotpotDevFullWikiDataset",
    "HotpotTestFullWikiDataset",
    "load_hotpot_train",
    "load_hotpot_dev_distractor",
    "load_hotpot_dev_fullwiki",
    "load_hotpot_test_fullwiki",
    "load_hotpot_any",
    # FEVER
    "FEVERLabel",
    "FEVEREvidence",
    "FEVERExample",
    "FEVERDataset",
    "load_fever",
    "load_fever_by_label",
    "get_fever_statistics",
    # Wiki Corpus
    "Passage",
    "WikiCorpusBuilder",
    "load_corpus_from_parquet",
    "load_corpus_from_jsonl",
]

