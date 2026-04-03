"""CLI runner for Phase 2 knowledge pyramid construction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List

from src.pyramid import KnowledgePyramidBuilder, PyramidConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 2 on chunked JSON from Phase 1.")
    parser.add_argument("input_path", type=Path, help="Path to chunk JSON produced by Phase 1")
    parser.add_argument("--output", type=Path, default=Path("output/pyramid.json"))
    parser.add_argument("--max-keywords", type=int, default=12)
    return parser.parse_args()


def load_chunks(input_path: Path) -> List[dict[str, Any]]:
    return json.loads(input_path.read_text(encoding="utf-8"))


def save_units(units: List[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(units, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    chunks = load_chunks(args.input_path)

    builder = KnowledgePyramidBuilder(PyramidConfig(max_keywords=args.max_keywords))
    units = builder.build(chunks)

    save_units(units, args.output)
    print(f"Built {len(units)} pyramid units")

    for unit in units:
        print(
            f"Chunk {unit['chunk_id']:>2} | "
            f"Category: {unit['category']} | "
            f"Keywords: {', '.join(unit['keywords'][:5])}"
        )

    print(f"Saved pyramid output to {args.output}")


if __name__ == "__main__":
    main()
