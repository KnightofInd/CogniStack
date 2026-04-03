"""Ingestion layer for preparing retrievable chunks."""

from .chunker import ChunkConfig, SlidingWindowChunker

__all__ = ["ChunkConfig", "SlidingWindowChunker"]
