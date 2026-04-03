"""CLI runner for Phase 1 ingestion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List

from src.ingestion import ChunkConfig, SlidingWindowChunker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 1 chunking on a .txt document.")
    parser.add_argument("input_path", type=Path, help="Path to the input .txt file")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--target-words", type=int, default=700)
    parser.add_argument("--min-words", type=int, default=500)
    parser.add_argument("--max-words", type=int, default=1000)
    parser.add_argument("--overlap-ratio", type=float, default=0.2)
    return parser.parse_args()


def save_chunks(chunks: List[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(chunks, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()

    input_text = args.input_path.read_text(encoding="utf-8")
    config = ChunkConfig(
        target_words=args.target_words,
        min_words=args.min_words,
        max_words=args.max_words,
        overlap_ratio=args.overlap_ratio,
    )
    chunker = SlidingWindowChunker(config)
    chunks = chunker.chunk_document(input_text)

    print(f"Created {len(chunks)} chunks")
    for chunk in chunks:
        preview = chunk["text"][:120].replace("\n", " ")
        print(
            f"Chunk {chunk['chunk_id']:>2}: {chunk['word_count']:>4} words | "
            f"sentences {chunk['start_sentence_index']}..{chunk['end_sentence_index']} | "
            f"{preview}"
        )

    if args.output is not None:
        save_chunks(chunks, args.output)
        print(f"Saved chunks to {args.output}")


if __name__ == "__main__":
    main()
