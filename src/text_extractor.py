"""
PDF Text Extractor Module

Extracts text from PDF files.
"""

import fitz
from pathlib import Path
from typing import Union
import re


class PDFTextExtractor:
    """Extracts text from PDF documents."""
    
    def extract_text(self, pdf_path: Union[str, Path]) -> str:
        """Extract all text from PDF."""
        doc = fitz.open(str(pdf_path))
        text = ""
        
        for page in doc:
            text += page.get_text()
        
        doc.close()
        return text
    
    def extract_text_by_page(self, pdf_path: Union[str, Path]) -> list:
        """Extract text page by page."""
        doc = fitz.open(str(pdf_path))
        pages = []
        
        for page_num, page in enumerate(doc):
            pages.append({
                'page_num': page_num,
                'text': page.get_text()
            })
        
        doc.close()
        return pages
    
    def clean_text(self, text: str) -> str:
        """Clean extracted text."""
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers
        text = re.sub(r'\n\d+\n', '\n', text)
        
        # Fix hyphenation
        text = re.sub(r'(\w+)-\s+\n(\w+)', r'\1\2', text)
        
        return text.strip()
    
    def extract_and_clean(self, pdf_path: Union[str, Path]) -> str:
        """Complete pipeline: extract and clean."""
        text = self.extract_text(pdf_path)
        return self.clean_text(text)
