"""
Embeddings Generator Module

Generates vector embeddings for text chunks.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union
from pathlib import Path


class EmbeddingsGenerator:
    """Generates embeddings using sentence transformers."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
    
    def encode(self, texts: Union[str, List[str]], 
               batch_size: int = 32,
               show_progress: bool = False) -> np.ndarray:
        """Generate embeddings for text(s)."""
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        return embeddings.astype('float32')
    
    def encode_chunks(self, chunks: List[dict], 
                     batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for chunks with metadata."""
        texts = [chunk['text'] for chunk in chunks]
        return self.encode(texts, batch_size=batch_size, show_progress=True)
    
    def save_embeddings(self, embeddings: np.ndarray, 
                       output_path: Union[str, Path]) -> None:
        """Save embeddings to disk."""
        np.save(str(output_path), embeddings)
    
    def load_embeddings(self, input_path: Union[str, Path]) -> np.ndarray:
        """Load embeddings from disk."""
        return np.load(str(input_path))
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        return self.dimension
