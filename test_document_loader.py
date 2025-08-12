#!/usr/bin/env python3
"""
Test script for Document Loader and Chunking System
Run this script to test your document processing pipeline
"""

import sys
import os
from pathlib import Path

# Add src to path so we can import our modules
sys.path.append(str(Path(__file__).parent / "src" / "foundation"))

from document_loader import DocumentLoader
from chunking import TextChunker


def main():
    print("🧠 RAG Document Processing Test")
    print("=" * 50)
    
    # Initialize components
    loader = DocumentLoader()
    chunker = TextChunker(chunk_size=300, overlap=50)  # Smaller chunks for testing
    
    # Check if documents directory exists
    docs_dir = Path("data/documents")
    if not docs_dir.exists():
        print(f"❌ Directory {docs_dir} does not exist!")
        print("Please create it and add some PDF files to test.")
        return
    
    # Check for PDF files
    pdf_files = list(docs_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"❌ No PDF files found in {docs_dir}")
        print("Please add some PDF files to test the system.")
        return
    
    print(f"📁 Found {len(pdf_files)} PDF files:")
    for pdf in pdf_files:
        print(f"   - {pdf.name}")
    print()
    
    # Test 1: Load documents
    print("🔄 Step 1: Loading documents...")
    documents = loader.load_directory("data/documents")
    
    if not documents:
        print("❌ No documents loaded successfully!")
        return
    
    # Show document stats
    doc_stats = loader.get_document_stats()
    print("📊 Document Statistics:")
    for key, value in doc_stats.items():
        if key != 'document_names':
            print(f"   {key}: {value}")
    print()
    
    # Test 2: Save processed text for inspection
    print("💾 Step 2: Saving processed text...")
    loader.save_processed_text()
    print("   ✅ Processed text saved to data/processed/")
    print()
    
    # Test 3: Chunk documents
    print("✂️  Step 3: Chunking documents...")
    
    # Test different chunking strategies
    strategies = ["sentences", "words", "paragraphs"]
    
    for strategy in strategies:
        print(f"\n--- Testing {strategy} chunking ---")
        chunks = chunker.chunk_documents(documents, strategy=strategy)
        
        if chunks:
            stats = chunker.get_chunking_stats(chunks)
            print(f"Chunking Statistics ({strategy}):")
            for key, value in stats.items():
                print(f"   {key}: {value}")
            
            # Show sample chunks
            print(f"\nSample chunks (first 2):")
            for i, chunk in enumerate(chunks[:2]):
                print(f"Chunk {i+1}:")
                print(f"   ID: {chunk.chunk_id}")
                print(f"   Words: {chunk.word_count}")
                print(f"   Text preview: {chunk.text[:150]}...")
                print()
        else:
            print(f"   ❌ No chunks created with {strategy} strategy")
    
    # Test 4: Single document detailed analysis
    if documents:
        print("🔍 Step 4: Detailed analysis of first document...")
        first_doc = documents[0]
        print(f"Analyzing: {first_doc['filename']}")
        
        # Chunk with different sizes
        chunk_sizes = [100, 300, 500]
        
        for size in chunk_sizes:
            test_chunker = TextChunker(chunk_size=size, overlap=25)
            chunks = test_chunker.chunk_document(first_doc, strategy="sentences")
            stats = test_chunker.get_chunking_stats(chunks)
            print(f"   Chunk size {size}: {stats['total_chunks']} chunks, avg {stats['avg_words_per_chunk']} words/chunk")
    
    print("\n✅ Testing complete!")
    print("\nNext steps:")
    print("1. Check data/processed/ for cleaned text files")
    print("2. Review the chunking results above")
    print("3. Adjust chunk_size and overlap parameters as needed")
    print("4. Ready to move on to embeddings and vector storage!")


if __name__ == "__main__":
    main() 