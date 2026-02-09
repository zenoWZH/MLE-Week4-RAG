"""
Week 4: RAG with arXiv Papers

This package provides RAG (Retrieval-Augmented Generation) utilities.
"""

from .arxiv_collector import ArxivCollector
from .text_extractor import PDFTextExtractor
from .text_chunker import TextChunker
from .embeddings_generator import EmbeddingsGenerator
from .vector_index import VectorIndex
from .rag_system import RAGSystem

__version__ = "1.0.0"
__all__ = [
    'ArxivCollector',
    'PDFTextExtractor',
    'TextChunker',
    'EmbeddingsGenerator',
    'VectorIndex',
    'RAGSystem'
]
