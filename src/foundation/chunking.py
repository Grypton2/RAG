"""
Text Chunking for RAG System
Splits documents into smaller, searchable chunks while preserving context
"""

import re
import nltk
from typing import List, Dict, Optional
import logging
from dataclasses import dataclass

# Download required NLTK data (run once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a text chunk with metadata"""
    text: str
    chunk_id: str
    source_document: str
    start_char: int
    end_char: int
    word_count: int
    chunk_index: int


class TextChunker:
    """
    Handles text chunking with various strategies
    """
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        """
        Initialize chunker with default parameters
        
        Args:
            chunk_size (int): Target number of words per chunk
            overlap (int): Number of words to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_by_words(self, text: str, document_name: str = "unknown") -> List[Chunk]:
        """
        Split text into chunks by word count
        
        Args:
            text (str): Text to chunk
            document_name (str): Name of source document
            
        Returns:
            List of Chunk objects
        """
        words = text.split()
        chunks = []
        
        if not words:
            return chunks
        
        start_idx = 0
        chunk_index = 0
        
        while start_idx < len(words):
            # Calculate end index
            end_idx = min(start_idx + self.chunk_size, len(words))
            
            # Extract chunk words
            chunk_words = words[start_idx:end_idx]
            chunk_text = ' '.join(chunk_words)
            
            # Calculate character positions (approximate)
            start_char = len(' '.join(words[:start_idx]))
            end_char = start_char + len(chunk_text)
            
            # Create chunk object
            chunk = Chunk(
                text=chunk_text,
                chunk_id=f"{document_name}_chunk_{chunk_index}",
                source_document=document_name,
                start_char=start_char,
                end_char=end_char,
                word_count=len(chunk_words),
                chunk_index=chunk_index
            )
            
            chunks.append(chunk)
            
            # Move to next chunk with overlap
            start_idx += self.chunk_size - self.overlap
            chunk_index += 1
        
        logger.info(f"Created {len(chunks)} word-based chunks from {document_name}")
        return chunks
    
    def chunk_by_sentences(self, text: str, document_name: str = "unknown") -> List[Chunk]:
        """
        Split text into chunks by sentences, respecting sentence boundaries
        
        Args:
            text (str): Text to chunk
            document_name (str): Name of source document
            
        Returns:
            List of Chunk objects
        """
        # Split into sentences
        sentences = nltk.sent_tokenize(text)
        chunks = []
        
        if not sentences:
            return chunks
        
        current_chunk = []
        current_word_count = 0
        chunk_index = 0
        start_char = 0
        
        for sentence in sentences:
            sentence_words = len(sentence.split())
            
            # If adding this sentence would exceed chunk size, create a chunk
            if current_word_count + sentence_words > self.chunk_size and current_chunk:
                # Create chunk from current sentences
                chunk_text = ' '.join(current_chunk)
                end_char = start_char + len(chunk_text)
                
                chunk = Chunk(
                    text=chunk_text,
                    chunk_id=f"{document_name}_sent_chunk_{chunk_index}",
                    source_document=document_name,
                    start_char=start_char,
                    end_char=end_char,
                    word_count=current_word_count,
                    chunk_index=chunk_index
                )
                
                chunks.append(chunk)
                
                # Start new chunk with overlap
                if self.overlap > 0 and len(current_chunk) > 1:
                    # Keep last few sentences for overlap
                    overlap_sentences = []
                    overlap_words = 0
                    
                    for sent in reversed(current_chunk):
                        sent_words = len(sent.split())
                        if overlap_words + sent_words <= self.overlap:
                            overlap_sentences.insert(0, sent)
                            overlap_words += sent_words
                        else:
                            break
                    
                    current_chunk = overlap_sentences
                    current_word_count = overlap_words
                    start_char = end_char - len(' '.join(overlap_sentences))
                else:
                    current_chunk = []
                    current_word_count = 0
                    start_char = end_char
                
                chunk_index += 1
            
            # Add current sentence to chunk
            current_chunk.append(sentence)
            current_word_count += sentence_words
        
        # Create final chunk if there's remaining content
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            end_char = start_char + len(chunk_text)
            
            chunk = Chunk(
                text=chunk_text,
                chunk_id=f"{document_name}_sent_chunk_{chunk_index}",
                source_document=document_name,
                start_char=start_char,
                end_char=end_char,
                word_count=current_word_count,
                chunk_index=chunk_index
            )
            
            chunks.append(chunk)
        
        logger.info(f"Created {len(chunks)} sentence-based chunks from {document_name}")
        return chunks
    
    def chunk_by_paragraphs(self, text: str, document_name: str = "unknown") -> List[Chunk]:
        """
        Split text into chunks by paragraphs, combining small paragraphs
        
        Args:
            text (str): Text to chunk
            document_name (str): Name of source document
            
        Returns:
            List of Chunk objects
        """
        # Split by double newlines (paragraphs)
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        chunks = []
        if not paragraphs:
            return chunks
        
        current_chunk = []
        current_word_count = 0
        chunk_index = 0
        start_char = 0
        
        for paragraph in paragraphs:
            paragraph_words = len(paragraph.split())
            
            # If paragraph alone exceeds chunk size, split it by sentences
            if paragraph_words > self.chunk_size:
                # First, finish current chunk if it has content
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    end_char = start_char + len(chunk_text)
                    
                    chunk = Chunk(
                        text=chunk_text,
                        chunk_id=f"{document_name}_para_chunk_{chunk_index}",
                        source_document=document_name,
                        start_char=start_char,
                        end_char=end_char,
                        word_count=current_word_count,
                        chunk_index=chunk_index
                    )
                    
                    chunks.append(chunk)
                    chunk_index += 1
                    start_char = end_char
                    current_chunk = []
                    current_word_count = 0
                
                # Split large paragraph by sentences
                large_para_chunks = self.chunk_by_sentences(paragraph, f"{document_name}_para")
                for lp_chunk in large_para_chunks:
                    lp_chunk.chunk_id = f"{document_name}_para_chunk_{chunk_index}"
                    lp_chunk.chunk_index = chunk_index
                    chunks.append(lp_chunk)
                    chunk_index += 1
                
                continue
            
            # If adding this paragraph would exceed chunk size, create a chunk
            if current_word_count + paragraph_words > self.chunk_size and current_chunk:
                chunk_text = '\n\n'.join(current_chunk)
                end_char = start_char + len(chunk_text)
                
                chunk = Chunk(
                    text=chunk_text,
                    chunk_id=f"{document_name}_para_chunk_{chunk_index}",
                    source_document=document_name,
                    start_char=start_char,
                    end_char=end_char,
                    word_count=current_word_count,
                    chunk_index=chunk_index
                )
                
                chunks.append(chunk)
                chunk_index += 1
                start_char = end_char
                current_chunk = []
                current_word_count = 0
            
            # Add paragraph to current chunk
            current_chunk.append(paragraph)
            current_word_count += paragraph_words
        
        # Create final chunk if there's remaining content
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            end_char = start_char + len(chunk_text)
            
            chunk = Chunk(
                text=chunk_text,
                chunk_id=f"{document_name}_para_chunk_{chunk_index}",
                source_document=document_name,
                start_char=start_char,
                end_char=end_char,
                word_count=current_word_count,
                chunk_index=chunk_index
            )
            
            chunks.append(chunk)
        
        logger.info(f"Created {len(chunks)} paragraph-based chunks from {document_name}")
        return chunks
    
    def chunk_document(self, document: Dict, strategy: str = "sentences") -> List[Chunk]:
        """
        Chunk a document using specified strategy
        
        Args:
            document (Dict): Document dictionary from DocumentLoader
            strategy (str): Chunking strategy - "words", "sentences", or "paragraphs"
            
        Returns:
            List of Chunk objects
        """
        text = document.get('content', '')
        doc_name = document.get('filename', 'unknown')
        
        if strategy == "words":
            return self.chunk_by_words(text, doc_name)
        elif strategy == "sentences":
            return self.chunk_by_sentences(text, doc_name)
        elif strategy == "paragraphs":
            return self.chunk_by_paragraphs(text, doc_name)
        else:
            logger.warning(f"Unknown strategy '{strategy}', using 'sentences'")
            return self.chunk_by_sentences(text, doc_name)
    
    def chunk_documents(self, documents: List[Dict], strategy: str = "sentences") -> List[Chunk]:
        """
        Chunk multiple documents
        
        Args:
            documents (List[Dict]): List of document dictionaries
            strategy (str): Chunking strategy
            
        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        
        for document in documents:
            chunks = self.chunk_document(document, strategy)
            all_chunks.extend(chunks)
        
        logger.info(f"Total chunks created: {len(all_chunks)}")
        return all_chunks
    
    def get_chunking_stats(self, chunks: List[Chunk]) -> Dict:
        """
        Get statistics about chunks
        
        Args:
            chunks (List[Chunk]): List of chunks
            
        Returns:
            Dictionary with chunk statistics
        """
        if not chunks:
            return {"message": "No chunks provided"}
        
        word_counts = [chunk.word_count for chunk in chunks]
        
        return {
            'total_chunks': len(chunks),
            'avg_words_per_chunk': round(sum(word_counts) / len(word_counts), 2),
            'min_words_per_chunk': min(word_counts),
            'max_words_per_chunk': max(word_counts),
            'total_words': sum(word_counts),
            'unique_documents': len(set(chunk.source_document for chunk in chunks))
        }


# Example usage and testing
if __name__ == "__main__":
    # Sample text for testing
    sample_text = """
    This is the first paragraph of our document. It contains several sentences that we want to test.
    This paragraph demonstrates how the chunking system works.
    
    This is the second paragraph. It's separated by a blank line from the first paragraph.
    We can see how different chunking strategies handle paragraph boundaries.
    
    The third paragraph is quite long and contains many sentences. This allows us to test how the system handles paragraphs that might exceed our target chunk size. We want to make sure that large paragraphs are properly split while maintaining readability and context. The chunking algorithm should respect sentence boundaries even when dealing with large blocks of text.
    """
    
    # Test chunking strategies
    chunker = TextChunker(chunk_size=50, overlap=10)
    
    # Test word-based chunking
    print("=== Word-based Chunking ===")
    word_chunks = chunker.chunk_by_words(sample_text, "sample_doc")
    for i, chunk in enumerate(word_chunks):
        print(f"Chunk {i}: {chunk.word_count} words")
        print(f"Text: {chunk.text[:100]}...")
        print()
    
    # Test sentence-based chunking
    print("=== Sentence-based Chunking ===")
    sent_chunks = chunker.chunk_by_sentences(sample_text, "sample_doc")
    for i, chunk in enumerate(sent_chunks):
        print(f"Chunk {i}: {chunk.word_count} words")
        print(f"Text: {chunk.text[:100]}...")
        print()
    
    # Print statistics
    stats = chunker.get_chunking_stats(sent_chunks)
    print("Chunking Statistics:")
    for key, value in stats.items():
        print(f"{key}: {value}") 