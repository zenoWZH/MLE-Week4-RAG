"""
Text Chunker Module

Chunks text for embeddings and retrieval.
"""

from typing import List


class TextChunker:
    """Chunks text into smaller pieces."""
    
    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_by_tokens(self, text: str) -> List[str]:
        """Chunk by approximate token count."""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), self.chunk_size - self.overlap):
            chunk = ' '.join(words[i:i + self.chunk_size])
            if len(chunk.split()) > 50:
                chunks.append(chunk)
        
        return chunks
    
    def chunk_by_paragraphs(self, text: str) -> List[str]:
        """Chunk by paragraphs with size limit."""
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = []
        current_size = 0
        
        for para in paragraphs:
            para_size = len(para.split())
            
            if current_size + para_size > self.chunk_size:
                if current_chunk:
                    chunks.append(' '.join(current_chunk))
                current_chunk = [para]
                current_size = para_size
            else:
                current_chunk.append(para)
                current_size += para_size
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def chunk_with_metadata(self, text: str, paper_id: str) -> List[dict]:
        """Chunk with metadata attached."""
        chunks = self.chunk_by_tokens(text)
        
        chunk_data = []
        for i, chunk in enumerate(chunks):
            chunk_data.append({
                'paper_id': paper_id,
                'chunk_id': f"{paper_id}_{i}",
                'text': chunk,
                'chunk_index': i
            })
        
        return chunk_data
