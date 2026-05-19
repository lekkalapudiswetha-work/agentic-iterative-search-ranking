from __future__ import annotations

import argparse
import json

from agentic_search.experiments.runner import run_all_experiments
from agentic_search.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run agentic iterative search experiments.")
    parser.add_argument(
        "--config",
        default="configs/msmarco_judged_full.yaml",
        help="Path to a YAML experiment config.",
    )
    args = parser.parse_args()
    summaries = run_all_experiments(load_config(args.config))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
