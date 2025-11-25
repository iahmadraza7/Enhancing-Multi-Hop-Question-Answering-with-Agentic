"""
Utility helpers for caching ReAct trajectories on disk.
"""

import json
import re
from pathlib import Path
from typing import Optional

from src.agent.react_loop import ReActTrajectory


class TrajectoryCache:
    """Simple JSON cache for storing and loading trajectories."""

    def __init__(self, cache_root: str):
        self.cache_root = Path(cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def _sanitize_example_id(self, example_id: str) -> str:
        return re.sub(r"[^a-zA-Z0-9._-]", "_", example_id)

    def _path_for(self, example_id: str) -> Path:
        safe_id = self._sanitize_example_id(example_id)
        return self.cache_root / f"{safe_id}.json"

    def load(self, example_id: str) -> Optional[ReActTrajectory]:
        path = self._path_for(example_id)
        if not path.exists():
            return None

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return ReActTrajectory.from_dict(data)

    def save(self, example_id: str, trajectory: ReActTrajectory) -> None:
        path = self._path_for(example_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(trajectory.to_dict(), f, ensure_ascii=False, indent=2)

