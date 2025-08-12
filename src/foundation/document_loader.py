"""
Document Loader for RAG System
Handles PDF loading, text extraction, and basic preprocessing
"""

import os
import re
# import fitz  # PyMuPDF
import pymupdf
from pathlib import Path
from typing import List, Dict, Optional
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    Handles loading and preprocessing of documents for RAG system
    Currently supports: PDF files, Text files (.txt, .md, .rtf)
    """
    
    def __init__(self):
        self.supported_extensions = ['.pdf', '.txt', '.md', '.rtf']
        self.documents = []
    
    def load_text_file(self, file_path: str) -> Dict[str, str]:
        """
        Load a single text file (txt, md, rtf)
        
        Args:
            file_path (str): Path to the text file
            
        Returns:
            Dict containing filename, content, and metadata
        """
        try:
            # Determine encoding
            encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
            text = ""
            encoding_used = None
            
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        text = f.read()
                    encoding_used = encoding
                    break
                except UnicodeDecodeError:
                    continue
            
            if not encoding_used:
                logger.error(f"Could not decode file {file_path} with any supported encoding")
                return None
            
            # Clean the extracted text
            cleaned_text = self._clean_text(text)
            
            # Get file info
            file_name = os.path.basename(file_path)
            file_size = os.path.getsize(file_path)
            
            document = {
                'filename': file_name,
                'filepath': file_path,
                'content': cleaned_text,
                'file_size': file_size,
                'page_count': 1,  # Text files are considered as single page
                'word_count': len(cleaned_text.split()),
                'encoding': encoding_used
            }
            
            logger.info(f"Successfully loaded {file_name}: {document['word_count']} words (encoding: {encoding_used})")
            return document
            
        except Exception as e:
            logger.error(f"Error loading text file {file_path}: {str(e)}")
            return None

    def load_pdf(self, file_path: str) -> Dict[str, str]:
        """
        Load a single PDF file and extract text
        
        Args:
            file_path (str): Path to the PDF file
            
        Returns:
            Dict containing filename, content, and metadata
        """
        try:
            # Open PDF
            doc = pymupdf.open(file_path)
            text = ""
            
            # Get page count before processing
            page_count = len(doc)
            
            # Extract text from each page
            for page_num in range(page_count):
                page = doc.load_page(page_num)
                text += page.get_text()
            
            # Close document after we're done with it
            doc.close()
            
            # Clean the extracted text
            cleaned_text = self._clean_text(text)
            
            # Get file info
            file_name = os.path.basename(file_path)
            file_size = os.path.getsize(file_path)
            
            document = {
                'filename': file_name,
                'filepath': file_path,
                'content': cleaned_text,
                'file_size': file_size,
                'page_count': page_count,  # Use the page count we got before closing
                'word_count': len(cleaned_text.split()),
                'encoding': 'pdf'  # Add encoding field for consistency
            }
            
            logger.info(f"Successfully loaded {file_name}: {document['word_count']} words")
            return document
            
        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {str(e)}")
            return None
    
    def _clean_text(self, text: str) -> str:
        """
        Clean extracted text by removing unwanted characters and formatting
        
        Args:
            text (str): Raw extracted text
            
        Returns:
            str: Cleaned text
        """
        if not text:
            return ""
        
        # Remove excessive whitespace but preserve paragraph breaks
        text = re.sub(r'[ \t]+', ' ', text)  # Replace multiple spaces/tabs with single space
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)  # Replace multiple newlines with double newline
        
        # For markdown files, clean up markdown syntax while preserving structure
        # Remove markdown headers but keep the text
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
        
        # Remove markdown links but keep the text: [text](url) -> text
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
        
        # Remove markdown emphasis markers but keep the text
        text = re.sub(r'\*\*([^\*]+)\*\*', r'\1', text)  # Bold
        text = re.sub(r'\*([^\*]+)\*', r'\1', text)  # Italic
        text = re.sub(r'_([^_]+)_', r'\1', text)  # Italic underscore
        
        # Remove markdown code blocks
        text = re.sub(r'```[^`]*```', '', text, flags=re.DOTALL)
        text = re.sub(r'`([^`]+)`', r'\1', text)  # Inline code
        
        # Remove page numbers (common patterns)
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        text = re.sub(r'Page \d+', '', text)
        
        # Remove headers/footers (lines with very few words) - but be more lenient for text files
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            words = line.strip().split()
            # Keep lines with more than 2 words for text files (less strict than PDFs)
            if len(words) > 2:
                # Keep substantial lines
                cleaned_lines.append(line.strip())
            elif len(words) > 0 and len(words) <= 2:
                # For short lines, keep if they look meaningful
                meaningful_words = [w for w in words if len(w) > 1 and not w.isdigit()]
                if meaningful_words or any(char.isalpha() for char in line):
                    cleaned_lines.append(line.strip())
        
        text = '\n'.join([line for line in cleaned_lines if line.strip()])
        
        # Fix common encoding issues
        text = text.replace('’', "'")  # Left single quote
        text = text.replace('‘', "'")  # Right single quote  
        text = text.replace('“', '"')  # Left double quote
        text = text.replace('”', '"')  # Right double quote
        text = text.replace('—', '-')  # Em dash
        text = text.replace('–', '-')  # En dash
        
        # Remove extra spaces but preserve single newlines
        text = re.sub(r' +', ' ', text)
        
        return text.strip()
    
    def load_directory(self, directory_path: str) -> List[Dict[str, str]]:
        """
        Load all supported documents from a directory
        
        Args:
            directory_path (str): Path to directory containing documents
            
        Returns:
            List of document dictionaries
        """
        documents = []
        directory = Path(directory_path)
        
        if not directory.exists():
            logger.error(f"Directory {directory_path} does not exist")
            return documents
        
        # Find all supported files
        supported_files = []
        for ext in self.supported_extensions:
            supported_files.extend(directory.glob(f"*{ext}"))
        
        logger.info(f"Found {len(supported_files)} supported files in {directory_path}")
        
        # Load each file
        for file_path in supported_files:
            if file_path.suffix.lower() == '.pdf':
                doc = self.load_pdf(str(file_path))
                if doc:
                    documents.append(doc)
            elif file_path.suffix.lower() in ['.txt', '.md', '.rtf']:
                doc = self.load_text_file(str(file_path))
                if doc:
                    documents.append(doc)
        
        self.documents = documents
        logger.info(f"Successfully loaded {len(documents)} documents")
        return documents
    
    def get_document_stats(self) -> Dict:
        """
        Get statistics about loaded documents
        
        Returns:
            Dictionary with document statistics
        """
        if not self.documents:
            return {"message": "No documents loaded"}
        
        total_docs = len(self.documents)
        total_words = sum(doc['word_count'] for doc in self.documents)
        total_pages = sum(doc['page_count'] for doc in self.documents)
        avg_words_per_doc = total_words / total_docs if total_docs > 0 else 0
        
        return {
            'total_documents': total_docs,
            'total_words': total_words,
            'total_pages': total_pages,
            'average_words_per_document': round(avg_words_per_doc, 2),
            'document_names': [doc['filename'] for doc in self.documents]
        }
    
    def save_processed_text(self, output_dir: str = "data/processed") -> None:
        """
        Save processed text to files for inspection
        
        Args:
            output_dir (str): Directory to save processed files
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for doc in self.documents:
            # Create output filename
            base_name = Path(doc['filename']).stem
            output_file = output_path / f"{base_name}_processed.txt"
            
            # Save processed text
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"Original file: {doc['filename']}\n")
                f.write(f"Word count: {doc['word_count']}\n")
                f.write(f"Page count: {doc['page_count']}\n")
                f.write("-" * 50 + "\n\n")
                f.write(doc['content'])
            
            logger.info(f"Saved processed text to {output_file}")


# Example usage and testing
if __name__ == "__main__":
    # Create loader instance
    loader = DocumentLoader()
    
    # Test with a single PDF (you'll need to put a PDF in data/documents/)
    # doc = loader.load_pdf("data/documents/sample.pdf")
    # if doc:
    #     print(f"Loaded: {doc['filename']}")
    #     print(f"Words: {doc['word_count']}")
    #     print(f"First 200 characters: {doc['content'][:200]}...")
    
    # Test with a single text file
    # doc = loader.load_text_file("data/documents/sample.txt")
    # if doc:
    #     print(f"Loaded: {doc['filename']}")
    #     print(f"Words: {doc['word_count']}")
    #     print(f"Encoding: {doc['encoding']}")
    #     print(f"First 200 characters: {doc['content'][:200]}...")
    
    # Load all documents from directory (now supports PDF, TXT, MD, RTF)
    documents = loader.load_directory("data/documents")
    
    # Print statistics
    stats = loader.get_document_stats()
    print("\nDocument Statistics:")
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Save processed files for inspection
    if documents:
        loader.save_processed_text()
        print(f"\nProcessed files saved to data/processed/")