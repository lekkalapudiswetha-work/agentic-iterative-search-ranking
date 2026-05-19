from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: dict[str, Any]
    retrieval: dict[str, Any]
    llm: dict[str, Any]
    agent: dict[str, Any]
    evaluation: dict[str, Any]


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return ExperimentConfig(
        dataset=raw["dataset"],
        retrieval=raw["retrieval"],
        llm=raw["llm"],
        agent=raw["agent"],
        evaluation=raw["evaluation"],
    )
