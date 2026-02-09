"""
RAG System Module

Complete RAG system combining retrieval and generation.
"""

from typing import List, Dict, Optional
import json
from pathlib import Path

from .embeddings_generator import EmbeddingsGenerator
from .vector_index import VectorIndex


class RAGSystem:
    """Complete RAG (Retrieval-Augmented Generation) system."""
    
    def __init__(self, 
                 index_path: Optional[str] = None,
                 chunks_path: Optional[str] = None,
                 model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize RAG system.
        
        Args:
            index_path: Path to FAISS index
            chunks_path: Path to chunks metadata JSON
            model_name: Embedding model name
        """
        self.embedder = EmbeddingsGenerator(model_name)
        
        # Load index
        if index_path and Path(index_path).exists():
            self.index = VectorIndex.from_file(index_path)
        else:
            self.index = VectorIndex(dimension=self.embedder.get_dimension())
        
        # Load chunks
        self.chunks = []
        if chunks_path and Path(chunks_path).exists():
            with open(chunks_path, 'r') as f:
                self.chunks = json.load(f)
    
    def add_documents(self, chunks: List[Dict]) -> None:
        """Add documents to RAG system."""
        # Generate embeddings
        embeddings = self.embedder.encode_chunks(chunks)
        
        # Add to index
        self.index.add(embeddings)
        
        # Store chunks
        self.chunks.extend(chunks)
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of retrieved chunks with metadata
        """
        # Encode query
        query_embedding = self.embedder.encode(query)
        
        # Search index
        distances, indices = self.index.search(query_embedding, k)
        
        # Format results
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.chunks):
                result = self.chunks[idx].copy()
                result['distance'] = float(dist)
                result['similarity'] = 1.0 / (1.0 + float(dist))
                results.append(result)
        
        return results
    
    def format_context(self, results: List[Dict]) -> str:
        """Format retrieval results as context."""
        context = "Retrieved Documents:\n\n"
        
        for i, result in enumerate(results, 1):
            context += f"Document {i}:\n"
            context += f"{result['text']}\n\n"
        
        return context
    
    def build_prompt(self, query: str, context: str) -> str:
        """Build RAG prompt with context."""
        prompt = f"""You are a helpful research assistant. Answer the question based on the provided context.

Context:
{context}

Question: {query}

Answer: Provide a clear, accurate answer based on the context. If the context doesn't contain enough information, say so."""
        
        return prompt
    
    def answer(self, query: str, k: int = 5, llm_client=None) -> Dict:
        """
        Complete RAG: retrieve + generate.
        
        Args:
            query: User question
            k: Number of documents to retrieve
            llm_client: Optional LLM client for generation
            
        Returns:
            Dictionary with query, retrieved docs, and response
        """
        # Retrieve
        results = self.search(query, k)
        context = self.format_context(results)
        
        # Generate
        if llm_client:
            prompt = self.build_prompt(query, context)
            response = llm_client.generate(prompt)
        else:
            # Simple response without LLM
            response = f"Found {len(results)} relevant documents. "
            if results:
                response += f"Top result: {results[0]['text'][:200]}..."
            else:
                response += "No relevant documents found."
        
        return {
            'query': query,
            'retrieved_count': len(results),
            'retrieved_docs': results,
            'context': context,
            'response': response
        }
    
    def save(self, index_path: str, chunks_path: str) -> None:
        """Save RAG system to disk."""
        # Save index
        self.index.save(index_path)
        
        # Save chunks
        with open(chunks_path, 'w') as f:
            json.dump(self.chunks, f, indent=2)
    
    def get_stats(self) -> Dict:
        """Get system statistics."""
        return {
            'num_documents': len(self.chunks),
            'num_vectors': self.index.get_size(),
            'embedding_dimension': self.embedder.get_dimension(),
            'model_name': self.embedder.model_name
        }
