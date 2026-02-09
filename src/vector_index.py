"""
Vector Index Module

FAISS-based vector index for similarity search.
"""

import faiss
import numpy as np
from pathlib import Path
from typing import Union, Tuple, List


class VectorIndex:
    """FAISS vector index wrapper."""
    
    def __init__(self, dimension: int, index_type: str = "Flat"):
        self.dimension = dimension
        self.index_type = index_type
        self.index = self._create_index(index_type)
    
    def _create_index(self, index_type: str) -> faiss.Index:
        """Create FAISS index."""
        if index_type == "Flat":
            return faiss.IndexFlatL2(self.dimension)
        elif index_type == "IVF":
            quantizer = faiss.IndexFlatL2(self.dimension)
            return faiss.IndexIVFFlat(quantizer, self.dimension, 100)
        else:
            raise ValueError(f"Unknown index type: {index_type}")
    
    def add(self, embeddings: np.ndarray) -> None:
        """Add vectors to index."""
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype('float32')
        
        if self.index_type == "IVF" and not self.index.is_trained:
            self.index.train(embeddings)
        
        self.index.add(embeddings)
    
    def search(self, query_embedding: np.ndarray, 
               k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar vectors."""
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype('float32')
        
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        distances, indices = self.index.search(query_embedding, k)
        return distances, indices
    
    def save(self, filepath: Union[str, Path]) -> None:
        """Save index to disk."""
        faiss.write_index(self.index, str(filepath))
    
    def load(self, filepath: Union[str, Path]) -> None:
        """Load index from disk."""
        self.index = faiss.read_index(str(filepath))
        self.dimension = self.index.d
    
    def get_size(self) -> int:
        """Get number of vectors in index."""
        return self.index.ntotal
    
    @classmethod
    def from_file(cls, filepath: Union[str, Path]) -> 'VectorIndex':
        """Create index from saved file."""
        loaded_index = faiss.read_index(str(filepath))
        
        vector_index = cls(dimension=loaded_index.d)
        vector_index.index = loaded_index
        
        return vector_index
