"""CLI runner for Phase 3 TF-IDF vectorization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List

from src.utils.vectorization import EncodingConfig, MultiLayerTfidfEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 3 TF-IDF encoding from pyramid JSON.")
    parser.add_argument("input_path", type=Path, help="Path to Phase 2 pyramid JSON")
    parser.add_argument("--output-dir", type=Path, default=Path("output/encoding"))
    return parser.parse_args()


def load_units(path: Path) -> List[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    units = load_units(args.input_path)

    encoder = MultiLayerTfidfEncoder(EncodingConfig())
    encoder.fit(units)
    encoder.save(args.output_dir)

    stats = encoder.stats()
    print("Phase 3 encoding completed")
    for layer, layer_stats in stats.items():
        print(
            f"Layer {layer:>8}: "
            f"docs={layer_stats['documents']}, features={layer_stats['features']}"
        )
    print(f"Saved encoding artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
