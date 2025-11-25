"""
Wikipedia corpus builder from HotpotQA data.

Constructs a searchable corpus of passages from HotpotQA contexts,
useful for dense retrieval indexing.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
from tqdm import tqdm

from .hotpot_loader import HotpotDataset, HotpotExample


@dataclass
class Passage:
    """Represents a single searchable passage."""

    doc_id: int
    title: str
    text: str
    sentence_idx: Optional[int] = None  # Sentence index within original document

    def to_dict(self) -> Dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "sentence_idx": self.sentence_idx,
        }


class WikiCorpusBuilder:
    """Builds a corpus of passages from HotpotQA training/dev data."""

    def __init__(self):
        """Initialize corpus builder."""
        self.passages: List[Passage] = []
        self.doc_id_counter = 0
        self.title_to_doc_ids: Dict[str, List[int]] = {}

    def add_example(
        self, example: HotpotExample, join_sentences: bool = True
    ) -> None:
        """
        Add passages from a single HotpotQA example to the corpus.

        Args:
            example: HotpotExample to process.
            join_sentences: If True, create one passage per sentence (recommended).
                           If False, join sentences into a single passage.
        """
        for context in example.context:
            title = context.title

            if join_sentences:
                # Create one passage per sentence for precise evidence alignment
                for sent_idx, sent in enumerate(context.sentences):
                    passage = Passage(
                        doc_id=self.doc_id_counter,
                        title=title,
                        text=sent,
                        sentence_idx=sent_idx,
                    )
                    self.passages.append(passage)

                    if title not in self.title_to_doc_ids:
                        self.title_to_doc_ids[title] = []
                    self.title_to_doc_ids[title].append(self.doc_id_counter)

                    self.doc_id_counter += 1
            else:
                # Create a single passage per title by joining sentences
                text = " ".join(context.sentences)
                passage = Passage(
                    doc_id=self.doc_id_counter,
                    title=title,
                    text=text,
                    sentence_idx=None,
                )
                self.passages.append(passage)

                if title not in self.title_to_doc_ids:
                    self.title_to_doc_ids[title] = []
                self.title_to_doc_ids[title].append(self.doc_id_counter)

                self.doc_id_counter += 1

    def add_dataset(
        self,
        dataset: HotpotDataset,
        join_sentences: bool = True,
        max_examples: Optional[int] = None,
    ) -> None:
        """
        Add passages from a full HotpotQA dataset.

        Args:
            dataset: HotpotDataset to process.
        join_sentences: When True, create per-sentence passages.
            max_examples: If set, only process first N examples.
        """
        n_examples = min(len(dataset), max_examples) if max_examples else len(dataset)

        for i in tqdm(range(n_examples), desc="Building corpus"):
            example = dataset[i]
            self.add_example(example, join_sentences=join_sentences)

    def get_passages(self) -> List[Passage]:
        """
        Get all passages in the corpus.

        Returns:
            List of Passage objects.
        """
        return self.passages

    def get_passage_by_id(self, doc_id: int) -> Optional[Passage]:
        """
        Retrieve a single passage by ID.

        Args:
            doc_id: The document ID.

        Returns:
            Passage object or None if not found.
        """
        for passage in self.passages:
            if passage.doc_id == doc_id:
                return passage
        return None

    def get_passages_by_title(self, title: str) -> List[Passage]:
        """
        Retrieve all passages with a given title.

        Args:
            title: Document title.

        Returns:
            List of Passage objects.
        """
        doc_ids = self.title_to_doc_ids.get(title, [])
        return [self.passages[did] for did in doc_ids if did < len(self.passages)]

    def get_statistics(self) -> Dict:
        """
        Get corpus statistics.

        Returns:
            Dictionary with corpus statistics.
        """
        unique_titles = len(self.title_to_doc_ids)
        total_text_length = sum(len(p.text) for p in self.passages)
        avg_text_length = total_text_length / len(self.passages) if self.passages else 0

        return {
            "total_passages": len(self.passages),
            "unique_titles": unique_titles,
            "total_text_length": total_text_length,
            "avg_text_length": avg_text_length,
            "doc_id_counter": self.doc_id_counter,
        }

    def save_to_parquet(self, output_path: str) -> None:
        """
        Save corpus to Parquet file.

        Args:
            output_path: Path to save parquet file.
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        data = [p.to_dict() for p in self.passages]
        df = pd.DataFrame(data)
        df.to_parquet(output_path, index=False)
        print(f"Corpus saved to {output_path} ({len(df)} passages)")

    def save_to_jsonl(self, output_path: str) -> None:
        """
        Save corpus to JSONL file.

        Args:
            output_path: Path to save JSONL file.
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        import json

        with open(output_path, "w", encoding="utf-8") as f:
            for passage in self.passages:
                f.write(json.dumps(passage.to_dict()) + "\n")
        print(f"Corpus saved to {output_path} ({len(self.passages)} passages)")


def load_corpus_from_parquet(file_path: str) -> List[Passage]:
    """
    Load corpus from Parquet file.

    Args:
        file_path: Path to parquet file.

    Returns:
        List of Passage objects.
    """
    df = pd.read_parquet(file_path)
    passages = []
    for _, row in df.iterrows():
        sentence_idx = row["sentence_idx"] if "sentence_idx" in df.columns else None
        passages.append(
            Passage(
                doc_id=row["doc_id"],
                title=row["title"],
                text=row["text"],
                sentence_idx=sentence_idx if pd.notna(sentence_idx) else None,
            )
        )
    return passages


def load_corpus_from_jsonl(file_path: str) -> List[Passage]:
    """
    Load corpus from JSONL file.

    Args:
        file_path: Path to JSONL file.

    Returns:
        List of Passage objects.
    """
    import json

    passages = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                passage = Passage(
                    doc_id=obj["doc_id"],
                    title=obj["title"],
                    text=obj["text"],
                    sentence_idx=obj.get("sentence_idx"),
                )
                passages.append(passage)
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: skipped malformed line: {e}")
                continue
    return passages

