"""
arXiv Collector Module

Collects research papers from arXiv API.
"""

import arxiv
from pathlib import Path
from typing import List, Dict, Optional
import json


class ArxivCollector:
    """Collects papers from arXiv."""
    
    def __init__(self, output_dir: str = "data/papers"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.client = arxiv.Client()
    
    def search(self, query: str, max_results: int = 50) -> List[Dict]:
        """Search arXiv and collect metadata."""
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )
        
        papers = []
        for paper in self.client.results(search):
            papers.append({
                'id': paper.get_short_id(),
                'title': paper.title,
                'authors': [a.name for a in paper.authors],
                'published': paper.published.isoformat(),
                'summary': paper.summary,
                'categories': paper.categories,
                'pdf_url': paper.pdf_url
            })
        
        return papers
    
    def download_papers(self, query: str, max_results: int = 50) -> List[Dict]:
        """Search and download papers."""
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )
        
        papers_data = []
        
        for paper in self.client.results(search):
            paper_id = paper.get_short_id()
            filename = f"{paper_id}.pdf"
            
            try:
                paper.download_pdf(dirpath=str(self.output_dir), filename=filename)
                
                papers_data.append({
                    'id': paper_id,
                    'title': paper.title,
                    'authors': [a.name for a in paper.authors],
                    'published': paper.published.isoformat(),
                    'summary': paper.summary,
                    'pdf_file': filename
                })
            except Exception as e:
                print(f"Error downloading {paper_id}: {e}")
        
        # Save metadata
        metadata_file = self.output_dir / "metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(papers_data, f, indent=2)
        
        return papers_data
